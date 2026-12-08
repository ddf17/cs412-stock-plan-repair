"""Align classifier inputs and audit time splits before filtering valid plans."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .config import LABEL_NO_ACTION, LABEL_NO_SUCCESS, TOOL_ORDER
from .features import FEATURES, reconcile_split, require_keys

TARGETS = (*TOOL_ORDER, LABEL_NO_SUCCESS)
SPLITS = ("train", "validation", "test")


def align(features, labels):
    for frame, name in ((features, "features"), (labels, "labels")):
        require_keys(frame, ["episode_id"], name)
    if set(features.episode_id) != set(labels.episode_id):
        missing = set(features.episode_id) - set(labels.episode_id)
        extra = set(labels.episode_id) - set(features.episode_id)
        raise ValueError(f"episode_id mismatch: {len(missing)} without labels, {len(extra)} without features")
    data = features.set_index("episode_id").copy()
    labels = labels.set_index("episode_id").loc[data.index]
    for key in ("date", "base_task_id", "seed"):
        if data[key].isna().any() or data[key].astype(str).str.strip().eq("").any():
            raise ValueError(f"features missing {key}")
        if key in labels and not data[key].astype(str).eq(labels[key].astype(str)).all():
            raise ValueError(f"{key} conflicts between labels and features")
    if "split" in labels:
        data["split"] = reconcile_split(data.split, labels.split)
    if not labels.label.isin([*TARGETS, LABEL_NO_ACTION]).all():
        raise ValueError("Unknown or missing target label")
    valid = labels.label.eq(LABEL_NO_ACTION)
    for source in (data, labels):
        if not source.original_valid.astype(str).str.lower().eq(valid.map({True: "true", False: "false"})).all():
            raise ValueError("original_valid disagrees with label=no_action")
    data["label"] = labels.label
    for col in ("any_timeout", "time_limit_s"):
        if col in labels:
            data[col] = labels[col]
    data[list(FEATURES)] = data[list(FEATURES)].apply(pd.to_numeric, errors="raise")
    if np.isinf(data[list(FEATURES)].to_numpy(dtype=float)).any():
        raise ValueError("Unexpected infinite feature value")
    dates = pd.to_datetime(data.date, format="%Y-%m-%d", errors="raise")
    data["week"] = (dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")).dt.strftime("%Y-%m-%d")
    return data.reset_index().sort_values(["date", "episode_id"]).reset_index(drop=True)


def assign_splits(data, toy=False):
    data = data.copy()
    data["source_split"] = data.split
    if toy:
        if not data.split.eq("toy").fillna(False).all():
            raise ValueError("--toy requires source split=toy on every episode")
        weeks = sorted(data.week.unique())
        n = len(weeks)
        parts = [weeks[:3*n//5], weeks[3*n//5:4*n//5], weeks[4*n//5:]]
        data["split"] = data.week.map({w: s for s, part in zip(SPLITS, parts) for w in part})
    else:
        if not data.split.isin([*SPLITS, "pilot", "generalization"]).all():
            raise ValueError("Formal episodes need the team's fixed split; use --toy only for toy inputs")
        data = data[data.split.isin(SPLITS)].copy()

    for key in ("week", "base_task_id"):
        if data.groupby(key).split.nunique().gt(1).any():
            raise ValueError(f"{key} crosses splits")
    weeks = data[["week", "split"]].drop_duplicates().sort_values("week")
    if weeks.split.drop_duplicates().tolist() != list(SPLITS) or not weeks.split.map(SPLITS.index).is_monotonic_increasing:
        raise ValueError("Expected nonempty chronological train, validation and test weeks")
    # Teams may round individual block lengths or the cumulative cut points.
    n = len(weeks)
    n_train, n_val = (int(weeks.split.eq(s).sum()) for s in SPLITS[:2])
    def rounded(value):
        return (math.floor(value), math.ceil(value))
    if (n_train not in rounded(3 * n / 5)
            or (n_val not in rounded(n / 5) and n_train + n_val not in rounded(4 * n / 5))):
        raise ValueError(f"Fixed split inconsistent with 60/20/20: {n_train}/{n_val}/{n-n_train-n_val} weeks")
    if "time_limit_s" in data and (data.time_limit_s.isna().any() or data.time_limit_s.nunique() != 1):
        raise ValueError("Labels do not share a fixed time_limit_s")
    return data


def week_folds(train):
    """Three expanding folds over unique invalid-training weeks, then map to rows."""
    weeks = np.array(sorted(train.week.unique()))
    if len(weeks) < 4:
        raise ValueError("Three expanding folds require at least four distinct invalid-training weeks")
    folds = []
    for left, right in TimeSeriesSplit(n_splits=3).split(weeks):
        fit = train[train.week.isin(weeks[left])]
        check = train[train.week.isin(weeks[right])]
        if set(fit.base_task_id) & set(check.base_task_id):
            raise ValueError("base_task_id crosses a CV fold")
        folds.append((fit, check))
    return folds
