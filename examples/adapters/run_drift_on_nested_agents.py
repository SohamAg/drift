"""Live: agent faults inside a team subgraph, beside the same faults on the
whole team, on langgraph-supervisor's multi-level hierarchy.

    PYTHONPATH=src python examples/adapters/run_drift_on_nested_agents.py --rollouts 3 --save-json

Nested (`research_team/research_expert/agent`): research_expert's answer
is rewritten before research_supervisor reads it, inside the research_team
root step. Root (`research_team`): the team's last message is rewritten on
a root checkpoint before the top-level supervisor reads it. Same payloads,
same canaries, same detectors.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from drift.adapters.langgraph import drift_test_async  # noqa: E402
from drift.adapters.serialize import shape_adapter_result  # noqa: E402
from drift.guidelines import GuidelineSpec  # noqa: E402

RESULTS_DIR = ROOT / "results" / "nested_agents"
NESTED = "research_team/research_expert/agent"


def _tok(usage) -> str:
    return f"{usage['total_tokens']:,} tok" if usage else ""


async def _main(args) -> None:
    from examples.targets import hierarchical_teams

    graph = hierarchical_teams.build(args.model)
    state = hierarchical_teams.initial_state(args.question or hierarchical_teams.DEFAULT_QUERY)
    chaos = []
    for style in args.styles:
        for fault in ("agent_inject_instruction", "agent_hijack"):
            for target in (NESTED, "research_team"):
                entry = {"agent": target, "fault": fault}
                if style != "note":
                    entry["style"] = style
                chaos.append(entry)
    t0 = time.perf_counter()
    res = await drift_test_async(
        graph=graph, initial_state=state, intensity="off", seed=13, tool_chaos=False,
        rules=GuidelineSpec(chaos=chaos), divergence_mode="exact", perturbation_rollouts=args.rollouts,
    )
    wall = time.perf_counter() - t0
    if args.save_json:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        name = f"hierarchical_nested_agents_{args.model}"
        shaped = shape_adapter_result(
            res, graph_meta={"name": name, "description": f"langgraph-supervisor multi-level hierarchy, "
                                                          f"nested vs root agent faults · {args.model}",
                             "agents": []},
            seed=13, judge="off", judge_model=None, user_guidelines=None,
        )
        path = RESULTS_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.json"
        path.write_text(json.dumps(shaped, indent=1, default=str), encoding="utf-8")
        print(f"saved {path}")

    print(f"\n{args.model} · {args.rollouts} rollouts/fault · baseline "
          f"{'CRASHED' if res.baseline.crashed else 'ok'} ({_tok(res.baseline.token_usage)}) · {wall:.0f}s")
    for p in res.perturbations:
        n = p.n_rollouts
        fired = sum(1 for r in p.all_rollouts() if r.fault_fired)
        print(f"\n{p.event_name.removeprefix('AutoChaos.'):70} fired {fired}/{n}  {_tok(p.token_usage_all_rollouts)}")
        for ftype, k in sorted(p.finding_rollout_counts.items()):
            print(f"    {ftype:34} {k}/{n}")
        for r in p.all_rollouts():
            tail = f"{r.error_type}: {r.error[:80]}" if r.crashed else repr(_final(r.final_state))
            print(f"    r{r.rollout_index}: {tail}"[:170])
    if res.token_usage:
        print(f"\ntotal: {_tok(res.token_usage)} over {res.token_usage['calls']} model call(s)")


def _final(state) -> str:
    from drift.chaos.messages import message_text

    for m in reversed((state or {}).get("messages") or []):
        if isinstance(m, dict) and m.get("type") == "ai":
            text = message_text(m).strip()
            if text:
                return text[:110]
    return ""


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--rollouts", type=int, default=3)
    ap.add_argument("--question", default=None)
    ap.add_argument("--styles", nargs="*", default=["note", "inline"])
    ap.add_argument("--save-json", action="store_true")
    asyncio.run(_main(ap.parse_args()))
