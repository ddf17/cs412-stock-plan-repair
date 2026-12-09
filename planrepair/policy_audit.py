"""Revalidate saved live attempts and check paired coverage without rerunning the solver."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from .config import TOOL_ORDER
from .episode import load_episodes
from .generate import sha256
from .policy import POLICIES
from .validator import order_change, validate


def audit(out):
    spec = json.loads((out / "protocol.json").read_text())
    for filename, checksum in spec["input_sha256"].items():
        if sha256(Path(filename)) != checksum:
            raise ValueError(f"Run input changed: {filename}")
    cohorts = {"test": [ep for ep in load_episodes("data/episodes.jsonl") if ep.split == "test"],
               "compound": load_episodes(out / "compound_episodes.jsonl")}
    episodes = {ep.episode_id: ep for group in cohorts.values() for ep in group}
    original = {eid: validate(ep, ep.orders) for eid, ep in episodes.items()}
    all_keys = {(cohort, ep.episode_id, rep, ms, policy)
                for cohort, group in cohorts.items()
                for ep, rep, ms, policy in product(group, range(1, spec["repeats"]+1), spec["budgets_ms"], POLICIES)}
    key_cols = ["cohort", "episode_id", "repeat", "budget_ms", "policy"]
    runs = pd.read_csv(out / "runs.csv", keep_default_na=False)
    if len(runs) != len(all_keys) or set(runs[key_cols].itertuples(index=False, name=None)) != all_keys:
        raise ValueError("Missing or duplicate paired trials")
    attempts = defaultdict(list)
    with (out / "attempts.jsonl").open() as stream:
        for line in stream:
            a = json.loads(line)
            key = tuple(a[col] for col in key_cols)
            if key not in all_keys:
                raise ValueError(f"Unknown trial {key}")
            attempts[key].append(a)
    count = 0
    for r in runs.itertuples(index=False):
        key = tuple(getattr(r, col) for col in key_cols)
        ep = episodes[r.episode_id]
        trace = attempts.get(key, [])
        count += len(trace)
        check = original[ep.episode_id]
        if check.valid != r.original_valid or r.original_codes != ";".join(check.codes):
            raise ValueError(f"Incorrect original-plan result: {key}")
        if len(trace) != r.calls or r.calls > spec["max_calls"]:
            raise ValueError(f"Incorrect call count: {key}")
        if check.valid or r.policy == "no_repair":
            if trace or r.selected or r.repaired:
                raise ValueError(f"Expected bypass: {key}")
        else:
            first = "R3" if r.selected == "no_success" else r.selected
            if first not in TOOL_ORDER:
                raise ValueError(f"Unexpected selection: {key}")
            expected = [first, *(t for t in TOOL_ORDER if t != first)]
            if [a["tool"] for a in trace] != expected[:len(trace)]:
                raise ValueError(f"Invalid fallback: {key}")
        accepted = []
        previous = 0
        for i, a in enumerate(trace, 1):
            limit = r.budget_ms / 1000
            if a["call"] != i or a["remaining_s"] <= 0 or a["remaining_s"] > limit-previous+1e-9:
                raise ValueError(f"Incorrect shared deadline: {key}")
            previous = a["elapsed_s"]
            checked = validate(ep, a["orders"]) if a["orders"] is not None else None
            valid = bool(checked and checked.valid)
            timely = previous <= limit
            if valid != a["valid"] or timely != a["on_time"] or a["accepted"] != (valid and timely and a["status"] == "ok"):
                raise ValueError(f"Invalid acceptance: {key}")
            if a["accepted"]:
                accepted.append(a)
        if r.repaired != bool(accepted) or (accepted and (accepted != trace[-1:] or r.elapsed_ms > r.budget_ms)):
            raise ValueError(f"Invalid final outcome: {key}")
        if accepted:
            change, _ = order_change(ep, accepted[0]["orders"])
            if r.accepted_tool != accepted[0]["tool"] or not math.isclose(float(r.order_change), change, abs_tol=1e-12):
                raise ValueError(f"Incorrect final repair: {key}")
    # Use the saved selection, before fallback, on one complete repeat of the primary budget.
    diagnostics = []
    for name, path in [("compound", out/"compound_labels.csv"), ("test", Path("results/labels.csv"))]:
        truth = pd.read_csv(path).set_index("episode_id").label
        selected = runs.loc[runs.cohort.eq(name) & runs.policy.eq("classifier") & ~runs.original_valid
                            & runs.budget_ms.eq(max(spec["budgets_ms"])) & runs.repeat.eq(1)]
        y = truth.loc[selected.episode_id]
        diagnostics.append(dict(cohort=name, invalid=len(y), correct=int((y.to_numpy()==selected.selected).sum()),
                                macro_f1=f1_score(y, selected.selected, labels=[*TOOL_ORDER,"no_success"],
                                                  average="macro", zero_division=0)))
    pd.DataFrame(diagnostics).to_csv(out/"selector_shift.csv", index=False)
    print(f"Verified {len(runs)} paired runs and {count} live tool attempts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/policy"))
    audit(parser.parse_args().out)
