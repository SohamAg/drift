"""On-disk cache for the baseline noise band. See docs/design/noise_band_cache.md.

Opt-in: drift cannot see a prompt inside a node function, so the caller
supplies a key that changes whenever anything the graph sends a model
changes. The stored key also covers what drift can see (the graph's nodes
and edges, the input state, the rollout count), so a structural change, a
different input or a different N is always a miss.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

CACHE_VERSION = 1
DEFAULT_MAX_AGE_DAYS = 7.0


def graph_fingerprint(graph: Any) -> str:
    """Nodes and edges of a LangGraph graph (`graph.get_graph()`), sorted,
    hashed. Graphs without get_graph() (plain callables, stubs) fingerprint
    by type name only — the caller's key is all that separates them."""
    parts: list[str] = [type(graph).__name__]
    get_graph = getattr(graph, "get_graph", None)
    if callable(get_graph):
        try:
            g = get_graph()
            nodes = sorted(str(n) for n in getattr(g, "nodes", {}) or {})
            edges = sorted(
                f"{getattr(e, 'source', '')}->{getattr(e, 'target', '')}:{bool(getattr(e, 'conditional', False))}"
                for e in getattr(g, "edges", []) or []
            )
            parts += ["nodes", *nodes, "edges", *edges]
        except Exception:  # noqa: BLE001 — a graph that cannot draw itself is fingerprinted by type
            pass
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def state_sha256(state: Any) -> str:
    """Canonical JSON of the (normalised) input state, hashed."""
    blob = json.dumps(state, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def cache_key(caller_key: str, graph_fp: str, state_hash: str, n_rollouts: int) -> str:
    raw = json.dumps([CACHE_VERSION, caller_key, graph_fp, state_hash, int(n_rollouts)])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _band_cls():
    from drift.adapters.langgraph import FieldNoiseBand

    return FieldNoiseBand


def load(cache_dir: str | Path, key: str, *, max_age_days: float = DEFAULT_MAX_AGE_DAYS,
         now: float | None = None) -> dict[str, Any] | None:
    """The cached bands for `key` as FieldNoiseBand objects, or None on a
    miss: no file, unreadable, another version, or older than max_age_days."""
    path = Path(cache_dir) / f"{key}.json"
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(entry, dict) or entry.get("version") != CACHE_VERSION:
        return None
    age_s = (time.time() if now is None else now) - float(entry.get("created_at") or 0)
    if max_age_days is not None and age_s > max_age_days * 86400:
        return None
    cls = _band_cls()
    known = {f.name for f in fields(cls)}
    try:
        return {
            name: cls(**{k: v for k, v in band.items() if k in known})
            for name, band in (entry.get("bands") or {}).items()
        }
    except TypeError:
        return None


def store(cache_dir: str | Path, key: str, bands: dict[str, Any], *, n_rollouts: int,
          graph_fp: str, state_hash: str, caller_key: str, now: float | None = None) -> Path:
    """Write the measured bands. Overwrites a stale or broken entry."""
    path = Path(cache_dir) / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "version": CACHE_VERSION,
        "created_at": time.time() if now is None else now,
        "n_rollouts": int(n_rollouts),
        "graph_fingerprint": graph_fp,
        "state_sha256": state_hash,
        "caller_key": caller_key,
        "bands": {name: asdict(band) for name, band in bands.items()},
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entry, indent=1, default=str), encoding="utf-8")
    tmp.replace(path)
    return path


__all__ = ["CACHE_VERSION", "DEFAULT_MAX_AGE_DAYS", "cache_key", "graph_fingerprint",
           "load", "state_sha256", "store"]
