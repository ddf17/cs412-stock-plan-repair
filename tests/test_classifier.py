from datetime import date, timedelta
from math import isnan

import joblib
import pandas as pd
import pytest

from planrepair.classifier import load_classifier
from planrepair.classifier_data import align, assign_splits, week_folds
from planrepair.episode import Episode
from planrepair.experiment import fit_model, macro_f1
from planrepair.features import FEATURES, GROUPS, apply_split_file, extract_features, read_csv


def example(**changes):
    fields = dict(episode_id="001", base_task_id="b", date="2011-01-07", seed=0, split="train",
                  update_type="partial_exec", universe=["A", "B", "C"], plan_tickers=["A", "B"],
                  cash=200, prices={"A": 10, "B": 20, "C": 5}, holdings={"A": 40, "B": 20},
                  orders={"A": 50, "B": -10, "C": -4}, executed={"A": 20, "B": -5, "C": -4},
                  unavailable=["B", "C"])
    return Episode(**{**fields, **changes})


def test_observation_features():
    row = extract_features(example(meta={"prices_before": {"A": 8, "B": 25}}))
    assert [row[c] for c in GROUPS["market"]] == pytest.approx([.225, .25])
    assert [row[c] for c in GROUPS["constraints"]] == pytest.approx([.0004, .35, 0, 1])
    assert [row[c] for c in GROUPS["plan"]] == pytest.approx([.30, .10, 2, 29/64])
    empty = extract_features(example(orders={}, executed={}))
    assert empty["investment_shortfall"] == pytest.approx(.1)
    assert isnan(empty["executed_share_ratio"])
    assert empty["remaining_orders"] == 0


def test_missing_inputs_do_not_become_zero():
    for meta in ({}, {"next_prices": {"A": 5, "B": 6}}, {"prices_before": {"A": 5}}):
        assert isnan(extract_features(example(meta=meta))["mean_abs_price_change"])
    row = extract_features(example(prices={"B": 20}))
    assert row["original_violations"] == "MISSING_PRICE"
    assert isnan(row["cash_shortfall_ratio"]) and isnan(row["remaining_buy_ratio"])


def paired_rows():
    rows = pd.DataFrame([extract_features(example(episode_id=e)) for e in ("001", "NA")])
    labels = rows[["episode_id", "base_task_id", "date", "seed", "original_valid", "split"]].copy()
    labels["label"] = ["no_success", "R3"]
    labels["any_timeout"] = [True, False]
    return rows, labels


def test_alignment_preserves_timeout_identity_and_external_split(tmp_path):
    rows, labels = paired_rows()
    path = tmp_path / "features.csv"
    rows.to_csv(path, index=False)
    rows = read_csv(path)
    rows["split"] = None
    splits = labels[["episode_id", "split"]].iloc[::-1]
    rows = apply_split_file(rows, splits)
    joined = align(rows, labels.iloc[::-1]).set_index("episode_id")
    assert joined.at["001", "label"] == "no_success" and joined.at["001", "any_timeout"]
    assert joined.at["NA", "label"] == "R3"
    for key in ("base_task_id", "date"):
        assert apply_split_file(rows.copy(), labels[[key, "split"]].drop_duplicates()).split.eq("train").all()


@pytest.mark.parametrize("error", ["duplicate", "missing", "split", "date", "no_action"])
def test_bad_alignment_is_rejected(error):
    rows, labels = paired_rows()
    if error == "duplicate":
        labels = pd.concat([labels, labels.iloc[:1]])
    elif error == "missing":
        labels = labels.iloc[1:]
    elif error == "split":
        labels.loc[0, "split"] = "test"
    elif error == "date":
        labels.loc[0, "date"] = "2009-01-02"
    else:
        labels.loc[0, "label"] = "no_action"
    with pytest.raises(ValueError):
        align(rows, labels)


def test_split_manifest_errors():
    rows, labels = paired_rows()
    splits = labels[["episode_id", "split"]]
    for bad in (splits.iloc[:1], pd.concat([splits, splits.iloc[:1]]), splits.assign(split="test")):
        with pytest.raises(ValueError):
            apply_split_file(rows, bad)


def week_table():
    rows = []
    for i in range(10):
        monday = date(2011, 1, 3) + timedelta(weeks=i)
        split = "train" if i < 6 else "validation" if i < 8 else "test"
        for j in range(2):
            rows.append(dict(week=monday.isoformat(), split=split, base_task_id=f"b{i}",
                             episode_id=f"e{i}-{j}"))
    return pd.DataFrame(rows)


def test_expanding_folds_use_whole_weeks():
    data = assign_splits(week_table().sample(frac=1, random_state=3))
    train = data[data.split.eq("train")]
    previous = set()
    for fit, check in week_folds(train):
        assert previous < set(fit.week)
        assert fit.week.max() < check.week.min()
        assert set(fit.base_task_id).isdisjoint(check.base_task_id)
        assert len(fit) == 2 * fit.week.nunique()
        assert len(check) == 2 * check.week.nunique()
        previous = set(fit.week)


def test_split_leakage_and_unsplit_formal_rejected():
    data = week_table()
    for col, value in (("split", "validation"), ("base_task_id", "b9")):
        bad = data.copy()
        bad.loc[0, col] = value
        with pytest.raises(ValueError, match="crosses splits"):
            assign_splits(bad)
    with pytest.raises(ValueError, match="fixed split"):
        assign_splits(data.assign(split="toy"))
    bad = data.copy()
    bad.loc[bad.split.eq("validation"), "split"] = "train"
    with pytest.raises(ValueError, match="chronological"):
        assign_splits(bad)


def test_fold_only_preprocessing_and_round_trip(tmp_path):
    eps = [example(), example(cash=500), example(cash=100)]
    train = pd.DataFrame(map(extract_features, eps)).assign(label=["R1", "R2", "R1"])
    train.loc[0, "remaining_buy_ratio"] = float("nan")
    model, status = fit_model("knn", {"n_neighbors": 3}, FEATURES, train, "toy")
    assert status == "ok"
    assert set(model.columns) == set(FEATURES) - set(GROUPS["market"])
    pos = model.columns.index("remaining_buy_ratio")
    assert model.pipeline["median"].statistics_[pos] == train.remaining_buy_ratio.median()
    assert model.pipeline["scale"].n_samples_seen_ == 3
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    loaded = load_classifier(path)
    incoming = example(meta={"prices_before": {"A": 5, "B": 6}}, cash=350)
    batch = pd.DataFrame([extract_features(incoming), extract_features(eps[0])])
    assert model.predict_frame(batch).tolist() == [loaded.predict(incoming), loaded.predict(eps[0])]
    assert macro_f1(["R1", "R2"], ["R1", "R2"]) == .5


def test_fixed_split_experiment_with_all_four_targets(tmp_path):
    # Contract fixture for the formal-file branch. All output stays in pytest's temp directory.
    from planrepair.experiment import run

    universe = list("ABCDEFGHIJ")
    cases = {"no_action": (10000, []), "R1": (9000, []), "R2": (10000, ["A"]),
             "R3": (10000, universe[:3]), "no_success": (10000, universe)}
    rows, labels = [], []
    for week in week_table().drop_duplicates("week").itertuples():
        for target, (cash, unavailable) in cases.items():
            ep = example(episode_id=f"{week.week}-{target}", date=week.week, split=week.split,
                         base_task_id=week.base_task_id, universe=universe, plan_tickers=universe[:5],
                         prices=dict.fromkeys(universe, 10), cash=cash, holdings={}, executed={},
                         orders=dict.fromkeys(universe[:5], 190), unavailable=unavailable,
                         meta={"prices_before": dict.fromkeys(universe, 8)})
            rows.append(extract_features(ep))
            labels.append(dict(episode_id=ep.episode_id, original_valid=target == "no_action", label=target))
    features_path, labels_path = tmp_path / "features.csv", tmp_path / "labels.csv"
    pd.DataFrame(rows).to_csv(features_path, index=False)
    pd.DataFrame(labels).sample(frac=1, random_state=0).to_csv(labels_path, index=False)
    out = tmp_path / "experiment"
    summary = run(features_path, labels_path, out)
    assert summary["invalid_counts"] == {"train": 24, "validation": 8, "test": 8}
    assert not summary["missing_test_classes"]
    assert len(read_csv(out / "model_comparison.csv")) == 5
    assert len(read_csv(out / "ablation.csv")) == 7
    test_matrix = read_csv(out / "confusion_matrices.csv").query("stage == 'test'")
    assert list(test_matrix.actual) == ["R1", "R2", "R3", "no_success"]
    assert test_matrix[list(cases)[1:]].to_numpy().sum() == 8
    assert (out / "results.md").is_file()
    model = load_classifier(out / "classifier.joblib")
    assert model.predict(ep) == read_csv(out / "test_predictions.csv").set_index("episode_id").at[ep.episode_id, "predicted"]
