"""Offline labelling: run every tool on every episode and record outcomes.

Usage:
    python -m planrepair.label --episodes data/episodes.jsonl --out results/
           [--time-limit 1.0] [--include-valid]

Writes
  results/tool_outcomes.csv  one row per (episode, tool)
  results/labels.csv         one row per episode: first-success label
Label = first tool in R1 -> R2 -> R3 whose output passes the validator within
the time limit; otherwise no_success. Originally valid plans get no_action.
Timeouts are recorded separately and never counted as proven infeasible.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from .config import DEFAULT_TIME_LIMIT, LABEL_NO_ACTION, LABEL_NO_SUCCESS, TOOL_ORDER
from .episode import Episode, load_episodes
from .tools import TOOLS
from .validator import order_change, validate

ID_COLS = ["episode_id", "base_task_id", "date", "seed", "update_type", "split"]


def _ids(ep: Episode) -> dict:
    return {c: getattr(ep, c) for c in ID_COLS}


def run_tool(name: str, ep: Episode, time_limit: float) -> dict:
    t0 = time.perf_counter()
    try:
        out = TOOLS[name](ep, time_limit)
        status, orders, msg, info = out.status, out.orders, out.message, out.info
    except Exception as exc:  # a crashing tool is a failure, not a crash of the run
        status, orders, msg, info = "error", None, f"{type(exc).__name__}: {exc}", {}
    t1 = time.perf_counter()
    res = validate(ep, orders) if orders is not None else None
    t2 = time.perf_counter()

    tool_time = t1 - t0
    timed_out = status == "timeout" or tool_time > time_limit
    valid = bool(res and res.valid)
    success = valid and not timed_out
    change, n_changed = order_change(ep, orders) if orders is not None else (None, None)

    if success:
        failure = ""
    elif timed_out:
        failure = "TIMEOUT"
    elif status != "ok":
        failure = status.upper()          # INFEASIBLE / ERROR
    else:
        failure = ";".join(res.codes)     # validator violation codes

    return {
        **_ids(ep),
        "tool": name,
        "tool_status": status,
        "success": success,
        "valid": valid,
        "timed_out": timed_out,
        "failure_reason": failure,
        "tool_time_s": round(tool_time, 6),
        "validate_time_s": round(t2 - t1, 6),
        "total_time_s": round(t2 - t0, 6),
        "order_change": change,
        "n_changed_orders": n_changed,
        "final_cash": res.final_cash if res else None,
        "invested_ratio": res.invested_ratio if res else None,
        "max_weight": res.max_weight if res else None,
        "solver_status": info.get("solver_status", ""),
        "message": msg,
        "orders_json": json.dumps(orders, sort_keys=True) if orders is not None else "",
    }


def label_episode(ep: Episode, time_limit: float, include_valid: bool = False):
    orig = validate(ep, ep.orders)
    rows = []
    if not orig.valid or include_valid:
        rows = [run_tool(n, ep, time_limit) for n in TOOL_ORDER]

    if orig.valid:
        label = LABEL_NO_ACTION
    else:
        label = next((r["tool"] for r in rows if r["success"]), LABEL_NO_SUCCESS)

    # cost of the fixed R1 -> R2 -> R3 cascade up to the label (handy for section 4)
    cascade_time, cascade_calls = 0.0, 0
    for r in rows:
        cascade_time += r["total_time_s"]
        cascade_calls += 1
        if r["success"]:
            break

    label_row = {
        **_ids(ep),
        "original_valid": orig.valid,
        "original_violations": ";".join(orig.codes),
        "label": label,
        "any_timeout": any(r["timed_out"] for r in rows),
        "timeout_tools": ";".join(r["tool"] for r in rows if r["timed_out"]),
        "success_tools": ";".join(r["tool"] for r in rows if r["success"]),
        "cascade_time_s": round(cascade_time, 6) if rows else 0.0,
        "cascade_calls": cascade_calls,
        "time_limit_s": time_limit,
    }
    return label_row, rows


def label_all(episodes: list[Episode], time_limit: float, include_valid: bool = False):
    labels, outcomes = [], []
    for ep in episodes:
        lr, rows = label_episode(ep, time_limit, include_valid)
        labels.append(lr)
        outcomes.extend(rows)
    return pd.DataFrame(labels), pd.DataFrame(outcomes)


def summarize(labels: pd.DataFrame, outcomes: pd.DataFrame) -> str:
    lines = [f"episodes: {len(labels)}"]
    lines.append("labels: " + ", ".join(f"{k}={v}" for k, v in Counter(labels["label"]).most_common()))
    if "update_type" in labels:
        ct = pd.crosstab(labels["update_type"], labels["label"])
        lines.append(ct.to_string())
    if len(outcomes):
        g = outcomes.groupby("tool").agg(
            success_rate=("success", "mean"),
            timeouts=("timed_out", "sum"),
            mean_ms=("total_time_s", lambda s: 1000 * s.mean()),
            p95_ms=("total_time_s", lambda s: 1000 * s.quantile(0.95)),
            max_ms=("total_time_s", lambda s: 1000 * s.max()),
        )
        lines.append(g.round(3).to_string())
        fails = outcomes.loc[~outcomes["success"], ["tool", "failure_reason"]].value_counts()
        if len(fails):
            lines.append("failure reasons:\n" + fails.to_string())
    return "\n\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--time-limit", type=float, default=DEFAULT_TIME_LIMIT)
    ap.add_argument("--include-valid", action="store_true",
                    help="also run tools on originally valid plans")
    args = ap.parse_args(argv)

    eps = load_episodes(args.episodes)
    labels, outcomes = label_all(eps, args.time_limit, args.include_valid)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels.to_csv(out / "labels.csv", index=False)
    outcomes.to_csv(out / "tool_outcomes.csv", index=False)
    print(summarize(labels, outcomes))
    print(f"\nwrote {out / 'labels.csv'} and {out / 'tool_outcomes.csv'}")


if __name__ == "__main__":
    main()
