"""Deliverables from labelling output: label-distribution figure and a repair example.

Usage:
    python -m planrepair.report plot    --labels results/labels.csv --out results/label_distribution.png
    python -m planrepair.report example --episodes data/episodes.jsonl --outcomes results/tool_outcomes.csv
                                        [--episode-id ID] [--out results/repair_example.md]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import TOOL_ORDER
from .episode import load_episodes
from .validator import validate

LABEL_ORDER = ["R1", "R2", "R3", "no_success", "no_action"]


def plot_labels(labels_csv: str, out_png: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(labels_csv)
    ct = pd.crosstab(df["update_type"], df["label"])
    ct = ct[[c for c in LABEL_ORDER if c in ct.columns]]
    ax = ct.plot(kind="bar", stacked=True, figsize=(6, 3.6), width=0.7)
    ax.set_xlabel("update type")
    ax.set_ylabel("episodes")
    ax.set_title(f"First-success label by update type (n={len(df)})")
    ax.legend(title="label", frameon=False, bbox_to_anchor=(1.0, 1.0))
    plt.xticks(rotation=0)
    plt.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=200)
    print(f"wrote {out_png}")


def _fmt_orders(o: dict) -> str:
    return ", ".join(f"{t} {q:+d}" for t, q in sorted(o.items())) or "(none)"


def write_example(episodes_path: str, outcomes_csv: str, episode_id: str | None, out_md: str) -> None:
    eps = {e.episode_id: e for e in load_episodes(episodes_path)}
    oc = pd.read_csv(outcomes_csv, keep_default_na=False)
    if episode_id is None:  # prefer a case where R1 fails but a later tool succeeds
        per_ep = oc.groupby("episode_id")
        for eid, g in per_ep:
            s = dict(zip(g["tool"], g["success"].astype(str) == "True"))
            if not s.get("R1") and (s.get("R2") or s.get("R3")):
                episode_id = eid
                break
        else:
            episode_id = oc["episode_id"].iloc[0]
    ep = eps[episode_id]
    orig = validate(ep, ep.orders)

    lines = [f"# Repair example: `{ep.episode_id}`", "",
             f"- update: **{ep.update_type}**, date {ep.date}, seed {ep.seed}",
             f"- portfolio value V0 = ${orig.portfolio_value:,.2f}, cash = ${ep.cash:,.2f}",
             f"- holdings: {_fmt_orders(ep.holdings)}",
             f"- executed: {_fmt_orders(ep.executed)}",
             f"- unavailable: {', '.join(ep.unavailable) or '(none)'}",
             f"- original plan: {_fmt_orders(ep.orders)}",
             f"- original violations: **{', '.join(orig.codes) or 'none'}**", "",
             "| tool | success | failure reason | change | time (ms) | new orders |",
             "| --- | --- | --- | --- | --- | --- |"]
    for _, r in oc[oc["episode_id"] == episode_id].iterrows():
        orders = json.loads(r["orders_json"]) if r["orders_json"] else {}
        ch = f"{float(r['order_change']):.4f}" if r["order_change"] != "" else "-"
        lines.append(f"| {r['tool']} | {r['success']} | {r['failure_reason'] or '-'} | {ch} | "
                     f"{1000 * float(r['total_time_s']):.1f} | {_fmt_orders(orders)} |")
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_md}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plot")
    p.add_argument("--labels", default="results/labels.csv")
    p.add_argument("--out", default="results/label_distribution.png")
    e = sub.add_parser("example")
    e.add_argument("--episodes", required=True)
    e.add_argument("--outcomes", default="results/tool_outcomes.csv")
    e.add_argument("--episode-id")
    e.add_argument("--out", default="results/repair_example.md")
    a = ap.parse_args(argv)
    if a.cmd == "plot":
        plot_labels(a.labels, a.out)
    else:
        write_example(a.episodes, a.outcomes, a.episode_id, a.out)


if __name__ == "__main__":
    main()
