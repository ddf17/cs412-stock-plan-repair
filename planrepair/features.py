"""Observation-time classifier inputs shared by CSV export and online prediction."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

from .config import MAX_WEIGHT_PCT, MIN_INVESTED_PCT
from .episode import Episode, iter_episodes
from .validator import validate

GROUPS = {
    "market": ("mean_abs_price_change", "max_abs_price_change"),
    "constraints": ("cash_shortfall_ratio", "concentration_excess",
                    "investment_shortfall", "blocked_tickers"),
    "plan": ("remaining_buy_ratio", "remaining_sell_ratio", "remaining_orders",
             "executed_share_ratio"),
}
FEATURES = tuple(col for cols in GROUPS.values() for col in cols)
IDS = ("episode_id", "base_task_id", "date", "seed", "split")
SCHEMA_VERSION = 1


def _price_changes(ep):
    # Require comparable coverage across plans. Only this observation-time key
    # is read from meta, even when the generator includes other diagnostics.
    before = ep.meta.get("prices_before") or {}
    changes = []
    for ticker in sorted(set(ep.plan_tickers)):
        old, new = before.get(ticker), ep.prices.get(ticker)
        if any(p is None or not math.isfinite(p) or p <= 0 for p in (old, new)):
            return math.nan, math.nan
        changes.append(abs(new / old - 1))
    return (sum(changes) / len(changes), max(changes)) if changes else (math.nan, math.nan)


def extract_features(ep: Episode) -> dict:
    """Return one row, including audit fields. Only FEATURES can enter the model."""
    result = validate(ep, ep.orders)
    v0 = result.portfolio_value
    mean_change, max_change = _price_changes(ep)
    row = {
        **{col: getattr(ep, col) for col in IDS},
        "original_valid": result.valid,
        "original_violations": ";".join(result.codes),
        "mean_abs_price_change": mean_change,
        "max_abs_price_change": max_change,
        **dict.fromkeys(GROUPS["constraints"] + GROUPS["plan"], math.nan),
    }
    if v0 > 0 and result.final_cash is not None:
        row.update(
            cash_shortfall_ratio=max(0, -result.final_cash) / v0,
            concentration_excess=max(0, result.max_weight - MAX_WEIGHT_PCT / 100),
            investment_shortfall=max(0, MIN_INVESTED_PCT / 100 - result.invested_ratio),
        )
    if "NON_INTEGER" not in result.codes:
        remaining = ep.remaining_original()
        row["remaining_orders"] = len(remaining)
        row["blocked_tickers"] = sum(not ep.is_tradable(t) for t in remaining)
        gross_shares = sum(abs(q) for q in ep.orders.values())
        if gross_shares:
            row["executed_share_ratio"] = sum(abs(q) for q in ep.executed.values()) / gross_shares
        if v0 > 0:
            buy = sum(round(ep.prices[t] * 100) * q for t, q in remaining.items() if q > 0)
            sell = sum(round(ep.prices[t] * 100) * -q for t, q in remaining.items() if q < 0)
            row.update(remaining_buy_ratio=buy / round(v0 * 100),
                       remaining_sell_ratio=sell / round(v0 * 100))
    return row


def read_csv(path):
    # Preserve identifiers such as "001" and "NA". Only an empty cell is missing.
    # Python's float parser round-trips the serialized feature values, including
    # values close to a decision threshold, across supported pandas versions.
    return pd.read_csv(path, dtype={c: str for c in IDS}, keep_default_na=False, na_values=[""],
                       converters={c: lambda value: float(value) if value else math.nan for c in FEATURES})


def require_keys(frame, cols, source):
    for col in cols:
        if col not in frame or frame[col].isna().any() or frame[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"{source}: missing {col}")
    if frame.duplicated(subset=cols).any():
        raise ValueError(f"{source}: duplicate {cols}")


def reconcile_split(embedded, supplied):
    conflict = embedded.notna() & supplied.notna() & embedded.ne(supplied)
    if conflict.any():
        raise ValueError(f"split conflict in {int(conflict.sum())} rows")
    return embedded.fillna(supplied)


def apply_split_file(frame, splits):
    key = next((k for k in ("episode_id", "base_task_id", "date") if k in splits), None)
    if not key or "split" not in splits or splits["split"].isna().any():
        raise ValueError("splits.csv requires episode_id, base_task_id or date and a split")
    require_keys(splits, [key], "splits.csv")
    if set(frame[key]) != set(splits[key]):
        raise ValueError(f"splits.csv has missing or extra {key} values")
    lookup = splits.set_index(key)
    for col in ("base_task_id", "date", "seed"):
        if col != key and col in lookup and not frame[col].astype(str).eq(frame[key].map(lookup[col]).astype(str)).all():
            raise ValueError(f"splits.csv conflicts with episodes on {col}")
    frame["split"] = reconcile_split(frame["split"], frame[key].map(lookup["split"]))
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--splits", help="Optional team split manifest")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    frame = pd.DataFrame(extract_features(ep) for ep in iter_episodes(args.episodes))
    require_keys(frame, ["episode_id"], "episodes")
    if args.splits:
        frame = apply_split_file(frame, read_csv(args.splits))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(f"Wrote {len(frame)} episodes to {args.out}")


if __name__ == "__main__":
    main()
