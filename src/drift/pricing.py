"""Turn recorded token usage into money, from a price table the user supplies.

drift ships no prices. They change, differ by contract and region, and a
wrong built-in price is worse than none. The table is YAML or JSON, US
dollars per million tokens:

    gpt-4o-mini*:        {input: 0.15, output: 0.60}
    claude-haiku-5-5*:   {input: 1.00, output: 5.00}

Keys match the model name the provider reported on each message
(drift.adapters.usage records it per step). An exact key wins; otherwise
the longest key ending in `*` whose prefix matches — providers report
dated names such as `gpt-4o-mini-2024-07-18`. Tokens from a model the
table does not price are listed in `unpriced_models`, and their cost is
left out rather than guessed; tokens with no model name at all are
counted in `unattributed_tokens`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class PriceTableError(ValueError):
    pass


def load_price_table(path: str | Path) -> dict[str, dict[str, float]]:
    """Read and validate a price table file (.json, else YAML)."""
    text = Path(path).read_text(encoding="utf-8")
    if str(path).lower().endswith(".json"):
        raw = json.loads(text)
    else:
        import yaml

        raw = yaml.safe_load(text)
    return validate_price_table(raw)


def validate_price_table(raw: Any) -> dict[str, dict[str, float]]:
    if not isinstance(raw, dict) or not raw:
        raise PriceTableError("price table must be a non-empty mapping of model -> {input, output}")
    out: dict[str, dict[str, float]] = {}
    for model, prices in raw.items():
        if not isinstance(prices, dict) or not {"input", "output"} <= set(prices):
            raise PriceTableError(f"{model!r}: needs 'input' and 'output' (USD per million tokens)")
        try:
            inp, outp = float(prices["input"]), float(prices["output"])
        except (TypeError, ValueError):
            raise PriceTableError(f"{model!r}: input and output must be numbers") from None
        if inp < 0 or outp < 0:
            raise PriceTableError(f"{model!r}: prices cannot be negative")
        out[str(model)] = {"input": inp, "output": outp}
    return out


def price_for(model: str, table: dict[str, dict[str, float]]) -> dict[str, float] | None:
    if model in table:
        return table[model]
    best = None
    for key, prices in table.items():
        if key.endswith("*") and model.startswith(key[:-1]):
            if best is None or len(key) > len(best[0]):
                best = (key, prices)
    return best[1] if best else None


def cost_of(usage: dict[str, Any] | None, table: dict[str, dict[str, float]]) -> dict[str, Any] | None:
    """{"usd": 0.0123, "by_model": {model: usd}, "unpriced_models": [...],
    "unattributed_tokens": N} for a usage dict; None when usage is None."""
    if not usage:
        return None
    by_model: dict[str, float] = {}
    unpriced: list[str] = []
    attributed = 0
    for model, u in sorted((usage.get("models") or {}).items()):
        attributed += int(u.get("total_tokens") or 0)
        prices = price_for(model, table)
        if prices is None:
            unpriced.append(model)
            continue
        by_model[model] = (int(u.get("input_tokens") or 0) * prices["input"]
                           + int(u.get("output_tokens") or 0) * prices["output"]) / 1_000_000
    return {
        "usd": round(sum(by_model.values()), 6),
        "by_model": {m: round(v, 6) for m, v in by_model.items()},
        "unpriced_models": unpriced,
        "unattributed_tokens": max(0, int(usage.get("total_tokens") or 0) - attributed),
    }


__all__ = ["PriceTableError", "cost_of", "load_price_table", "price_for", "validate_price_table"]
