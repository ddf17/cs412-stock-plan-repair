"""Run the frozen selector and five comparators on held-out weeks, on one CPU worker."""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from .classifier import load_classifier
from .config import LABEL_NO_ACTION, TOOL_ORDER
from .episode import load_episodes, save_episodes
from .generate import SOURCE_SHA256, load_market, make_base, perturb, sha256, split_weeks
from .label import label_all
from .policy import POLICIES, run_policy
from .tools import TOOLS
from .validator import validate

BUDGETS_MS = (1, 10, 100, 1000)
REPEATS = 3
ORDER_SEED = 412
COMPOUND_SEEDS = tuple(range(101, 107))
MODEL = Path("artifacts/formal/classifier/classifier.joblib")
FORMAL = Path("data/episodes.jsonl")
LABELS = Path("results/labels.csv")
SOURCE = Path("data/source/dow_jones_index.data")
PILOT = Path("data/pilot_episodes.jsonl")


def compound_episodes(market):
    """Compose two existing perturbations of the same freshly generated base."""
    episodes = []
    for i, (day, split) in enumerate(split_weeks(market).items()):
        if split != "test":
            continue
        for seed in COMPOUND_SEEDS:
            base, current, rng = make_base(market, day, seed, i, "compound")
            variants = {ep.update_type: ep for ep in perturb(base, current, rng, i)}
            ep, blocked = variants["cash"], variants["unavailable"]
            ep.update_type = "cash_unavailable"
            ep.episode_id = f"{ep.base_task_id}-{ep.update_type}"
            ep.split = "generalization"
            ep.unavailable = list(blocked.unavailable)
            ep.meta.update(unavailable_count=len(ep.unavailable),
                           negative_control=blocked.meta["negative_control"])
            episodes.append(ep)
    return episodes


def benchmark(cohorts, model, majority):
    rng = random.Random(ORDER_SEED)
    runs, trace = [], []
    for repeat in range(1, REPEATS + 1):
        blocks = [(name, ep, budget) for name, episodes in cohorts.items()
                  for ep in episodes for budget in BUDGETS_MS]
        rng.shuffle(blocks)
        for name, ep, budget in blocks:
            policies = list(POLICIES)
            rng.shuffle(policies)
            for policy in policies:
                key = dict(cohort=name, episode_id=ep.episode_id, repeat=repeat,
                           budget_ms=budget, policy=policy)
                result, attempts = run_policy(ep, policy, model, majority, budget / 1000)
                runs.append(dict(**key, base_task_id=ep.base_task_id, date=ep.date, seed=ep.seed,
                                 update_type=ep.update_type, control=ep.meta["negative_control"], **result))
                for i, attempt in enumerate(attempts, 1):
                    trace.append(dict(**key, call=i, **attempt))
        print(f"Finished paired repeat {repeat}/{REPEATS}", flush=True)
    return pd.DataFrame(runs), trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/policy"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    formal = load_episodes(FORMAL)
    labels = pd.read_csv(LABELS)
    if labels.episode_id.duplicated().any() or set(labels.episode_id) != {ep.episode_id for ep in formal}:
        raise ValueError("Formal labels and episodes do not match")
    train_ids = {ep.episode_id for ep in formal if ep.split == "train"}
    train_labels = labels.loc[labels.episode_id.isin(train_ids) & labels.label.ne(LABEL_NO_ACTION), "label"]
    majority = train_labels.mode().iloc[0]
    test = [ep for ep in formal if ep.split == "test"]
    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("Unexpected UCI price file")
    compound = compound_episodes(load_market(SOURCE))
    if (set(ep.date for ep in compound) != set(ep.date for ep in test)
            or {ep.base_task_id for ep in compound} & {ep.base_task_id for ep in formal}
            or any(ep.update_type == "cash_unavailable" for ep in formal)):
        raise ValueError("Compound holdout overlaps formal bases or violates the week protocol")
    model = load_classifier(MODEL)
    if model.dataset != "formal":
        raise ValueError("Expected frozen formal model")
    save_episodes(compound, out / "compound_episodes.jsonl")
    manifest = dict(budgets_ms=BUDGETS_MS, max_calls=len(TOOL_ORDER), repeats=REPEATS,
                    order_seed=ORDER_SEED, compound_seeds=COMPOUND_SEEDS, majority=majority,
                    majority_train_counts=train_labels.value_counts().to_dict(),
                    input_sha256={str(p): sha256(p) for p in (MODEL, FORMAL, LABELS, SOURCE, PILOT)},
                    python=platform.python_version(), system=platform.platform(), machine=platform.machine(),
                    native_thread_limit=1, cp_sat_workers=1, hash_seed=os.getenv("PYTHONHASHSEED"),
                    packages={p: version(p) for p in ("ortools", "scikit-learn", "pandas", "numpy")})
    (out / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with threadpool_limits(limits=1):
        warmup = next(ep for ep in load_episodes(PILOT) if not validate(ep, ep.orders).valid)
        model.predict(warmup)
        for tool in TOOLS.values():
            tool(warmup, 1.)
        rows, trace = benchmark({"test": test, "compound": compound}, model, majority)
        rows.to_csv(out / "runs.csv", index=False)
        with (out / "attempts.jsonl").open("w") as stream:
            for event in trace:
                stream.write(json.dumps(event, separators=(",", ":")) + "\n")
        # Offline labels only after the live benchmark; used for diagnosis and classifier metrics.
        truth, outcomes = label_all(compound, time_limit=1.0)
        truth.to_csv(out / "compound_labels.csv", index=False)
        outcomes.to_csv(out / "compound_tool_outcomes.csv", index=False)
    from .policy_results import summarize
    summarize(rows, out)


if __name__ == "__main__":
    main()
