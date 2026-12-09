"""Summaries from the observed online runs, without executing a repair."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .policy import POLICIES

N_BOOT = 5000
BOOT_SEED = 412
NAMES = ("No repair", "Majority first", "Fixed sequence", "R3 first", "Cash rule", "Classifier")


def summarize(runs, out: Path):
    invalid = runs.loc[~runs.original_valid].copy()
    keys = ["cohort", "budget_ms", "policy"]
    grouped = invalid.groupby(keys)
    summary = grouped.agg(episodes=("episode_id", "nunique"), trials=("repaired", "size"),
                          repairs=("repaired", "sum"), repair_rate=("repaired", "mean"),
                          mean_calls=("calls", "mean"), mean_ms=("elapsed_ms", "mean"),
                          median_ms=("elapsed_ms", "median"), p95_ms=("elapsed_ms", lambda x: x.quantile(.95)),
                          mean_change_on_success=("order_change", "mean"), late_trials=("over_budget", "sum"),
                          trials_with_tool_timeout=("any_tool_timeout", "sum"))
    # The same sampled weeks, episodes and repetitions are paired across all policies.
    differences = []
    for (cohort, budget), block in invalid.groupby(["cohort", "budget_ms"]):
        fields = ["repaired", "elapsed_ms", "calls"]
        indexed = block.set_index(["date", "episode_id", "repeat", "policy"])[fields].unstack()
        if indexed.isna().any().any() or set(indexed.columns.get_level_values("policy")) != set(POLICIES):
            raise ValueError("Incomplete paired results")
        by_week = indexed.groupby(level="date").sum()
        sizes = indexed.groupby(level="date").size().to_numpy()
        draws = np.random.default_rng(BOOT_SEED).integers(len(sizes), size=(N_BOOT, len(sizes)))
        denominator = sizes[draws].sum(axis=1)
        for policy in POLICIES:
            for metric in fields:
                totals = by_week[(metric, policy)].to_numpy()
                if metric == "repaired":
                    sampled = totals[draws].sum(axis=1) / denominator
                    lo, hi = np.quantile(sampled, [.025, .975])
                    summary.loc[(cohort, budget, policy), ["rate_ci_low", "rate_ci_high"]] = lo, hi
                if policy == "classifier":
                    continue
                delta = by_week[(metric, "classifier")].to_numpy() - totals
                ci = np.quantile(delta[draws].sum(axis=1) / denominator, [.025, .975])
                differences.append(dict(cohort=cohort, budget_ms=budget, comparator=policy,
                                        metric=metric, classifier_minus_comparator=delta.sum()/sizes.sum(),
                                        ci_low=ci[0], ci_high=ci[1], observation_weeks=len(sizes)))
    summary.to_csv(out / "summary.csv")
    pd.DataFrame(differences).to_csv(out / "paired_differences.csv", index=False)
    invalid.loc[~invalid.control].groupby(keys).agg(
        episodes=("episode_id", "nunique"), trials=("repaired", "size"), repair_rate=("repaired", "mean"),
        mean_calls=("calls", "mean"), mean_ms=("elapsed_ms", "mean")).to_csv(out / "without_controls.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True)
    colors = ("#777777", "#ad5800", "#478530", "#7650a5", "#a73550", "#146683")
    for ax, cohort, title in zip(axes, ("test", "compound"), ("Formal test", "Cash + unavailable")):
        table = summary.loc[cohort]
        for i, (policy, label) in enumerate(zip(POLICIES, NAMES)):
            rate = table.xs(policy, level="policy").repair_rate
            ax.plot(rate.index, rate * 100, label=label, marker=("x", "o", "s", "D", "^", "v")[i],
                    fillstyle="none", color=colors[i], linestyle=("-","--",":","-.","--","-")[i],
                    markersize=5+i/2, linewidth=1.4)
        ax.set(xscale="log", xticks=rate.index, xticklabels=rate.index, xlabel="Budget per episode (ms)",
               title=f"{title}  ·  {int(table.episodes.iloc[0])} invalid episodes", ylim=(-4, 104))
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Validated repairs within budget (%)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .15, 1, 1))
    fig.savefig(out / "budget_curve.png", dpi=200)
    plt.close(fig)
