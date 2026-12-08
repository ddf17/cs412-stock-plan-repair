"""Historical cohort contracts, temporal leakage and execution-accounting checks."""
import copy
import csv
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from planrepair.classifier_data import assign_splits
from planrepair.episode import load_episodes
from planrepair.features import FEATURES, apply_split_file, extract_features, read_csv
from planrepair.generate import audit, generate, load_market, main
from planrepair.validator import validate

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/source/dow_jones_index.data"


@pytest.fixture(scope="module")
def cohort():
    market = load_market(SOURCE)
    return market, generate(market)


def test_formal_schema_and_external_split_contract(cohort):
    market, episodes = cohort
    summary = audit(episodes, market)
    assert summary["base_tasks"] == 75
    assert Counter(ep.seed for ep in episodes) == {0: 100, 1: 100, 2: 100}
    assert Counter(ep.split for ep in episodes) == {"train": 180, "validation": 60, "test": 60}
    assert {len(v["weeks"]) for v in summary["splits"].values()} == {14, 5}
    features = pd.DataFrame(map(extract_features, episodes))
    assert not features[list(FEATURES)].isna().any().any()
    splits = read_csv(ROOT / "data/splits.csv")
    external = apply_split_file(features.copy().assign(split=None), splits)
    pd.testing.assert_series_equal(external.split, features.split, check_dtype=False)
    # Exercise the classifier's actual whole-calendar-week and ratio checks.
    aligned = features.copy()
    days = pd.to_datetime(aligned.date)
    aligned["week"] = (days - pd.to_timedelta(days.dt.day_of_week, unit="D")).dt.strftime("%Y-%m-%d")
    assert len(assign_splits(aligned)) == 300


def test_generation_is_byte_reproducible_and_round_trips(tmp_path):
    main(["--source", str(SOURCE), "--out", str(tmp_path)])
    names = ["episodes.jsonl", "splits.csv", "pilot_episodes.jsonl",
             "generation_manifest.json", "validation_report.json"]
    for name in names:
        assert (tmp_path / name).read_bytes() == (ROOT / "data" / name).read_bytes()
    assert len(load_episodes(tmp_path / "episodes.jsonl")) == 300
    manifest = json.loads((tmp_path / "generation_manifest.json").read_text())
    for name, digest in manifest["outputs_sha256"].items():
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest


def test_next_week_columns_have_no_effect(tmp_path, cohort):
    with SOURCE.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    for row in rows:
        for key in fields:
            if key.startswith("next_weeks_") or key == "percent_change_next_weeks_price":
                row[key] = "FORBIDDEN_FUTURE_VALUE"
    altered = tmp_path / "altered.csv"
    with altered.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    assert generate(load_market(altered)) == cohort[1]


def test_later_market_prices_cannot_change_earlier_episodes(cohort):
    market, episodes = cohort
    changed = copy.deepcopy(market)
    cutoff = "2011-05-27"
    for day, stocks in changed.items():
        if day >= cutoff:
            for ticker in stocks:
                stocks[ticker] *= 2
    assert [ep for ep in generate(changed) if ep.date < cutoff] == [
        ep for ep in episodes if ep.date < cutoff]


def test_partial_fills_reconcile_without_double_counting(cohort):
    _, episodes = cohort
    saw_buy = saw_sell = False
    for ep in episodes:
        if ep.update_type != "partial_exec":
            continue
        cash = Decimal(ep.meta["initial_cash_cents"])
        holdings = dict(ep.meta["initial_holdings"])
        for fill in ep.meta["fills"]:
            qty, price = fill["shares"], fill["price_cents"]
            saw_buy |= qty > 0
            saw_sell |= qty < 0
            commission = int((Decimal(abs(qty) * price) / 1000).to_integral_value(rounding="ROUND_CEILING"))
            cash -= qty * price + commission
            holdings[fill["ticker"]] = holdings.get(fill["ticker"], 0) + qty
            assert cash >= 0
        assert cash == Decimal(str(ep.cash)) * 100
        assert {t: q for t, q in holdings.items() if q} == ep.holdings
        checked = validate(ep, ep.orders)
        expected_final = {t: ep.holdings.get(t, 0) + ep.orders.get(t, 0) - ep.executed.get(t, 0)
                          for t in ep.universe}
        assert checked.final_holdings == {t: q for t, q in expected_final.items() if q}
    assert saw_buy and saw_sell


@pytest.mark.parametrize("tamper", ["cash", "fee", "split", "price", "fractional_shares"])
def test_audit_rejects_corrupted_handoff(cohort, tamper):
    market, originals = cohort
    episodes = copy.deepcopy(originals)
    ep = next(ep for ep in episodes if ep.meta["fills"])
    if tamper == "cash":
        ep.cash += .01
    elif tamper == "fee":
        ep.meta["fills"][0]["fee_cents"] += 1
    elif tamper == "split":
        ep.split = "test"
    elif tamper == "price":
        ep.prices[ep.universe[0]] += .01
    else:
        ep.holdings[ep.universe[0]] = .5
    with pytest.raises(ValueError):
        audit(episodes, market)


def test_pilot_is_separate_and_only_uses_early_training_weeks(cohort):
    market, formal = cohort
    pilot = generate(market, pilot=True)
    assert audit(pilot, market, pilot=True)["episodes"] == 40
    assert {ep.base_task_id for ep in pilot}.isdisjoint(ep.base_task_id for ep in formal)
    assert {ep.episode_id for ep in pilot}.isdisjoint(ep.episode_id for ep in formal)
    assert all(ep.split == "pilot" and ep.date <= "2011-02-11" for ep in pilot)
    assert {len(ep.unavailable) for ep in pilot if ep.update_type == "unavailable"} == {1, 2, 3, 4, 10}
