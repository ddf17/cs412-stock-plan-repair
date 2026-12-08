"""Reproducible historical-price episodes; never reads future-return columns.

Run from the repository root: python -m planrepair.generate
The checked-in UCI source is pinned by SHA256. No network or solver is used.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from .episode import Episode, load_episodes, save_episodes
from .validator import validate

SOURCE_SHA256 = "24b8f83168153d9cd0bc6121d3979bd8c70fb7b58a94b920194135cbe003090b"
SOURCE_URL = "https://archive.ics.uci.edu/static/public/312/dow%2Bjones%2Bindex.zip"
UPDATE_TYPES = ("price", "cash", "unavailable", "partial_exec")
FORMAL_SEEDS = (0, 1, 2)
PILOT_SEED = 10000
CAPITAL_CENTS = 10_000_000  # USD 100,000
UNAVAILABLE_COUNTS = (1, 2, 3, 4, 10)
VERSION = 1


def cents(value) -> int:
    return int((Decimal(str(value).replace("$", "")) * 100).quantize(
        Decimal("1"), rounding=ROUND_HALF_UP))


def dollars(value: int) -> float:
    return value / 100


def fee(price_c: int, qty: int) -> int:
    return (price_c * abs(qty) + 999) // 1000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_market(path: Path):
    """Read only stock/date/close: next_weeks_* are intentionally inaccessible."""
    market = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            day = datetime.strptime(row["date"], "%m/%d/%Y").date().isoformat()
            ticker, price = row["stock"], cents(row["close"])
            if ticker in market[day] or price <= 0:
                raise ValueError(f"Duplicate or invalid observation: {day}, {ticker}")
            market[day][ticker] = price
    if len(market) < 8:
        raise ValueError("Need at least eight observation dates")
    return dict(sorted(market.items()))


def split_weeks(market):
    weeks = list(market)[1:]  # first observation is only a price lag
    train_end, val_end = 3 * len(weeks) // 5, 4 * len(weeks) // 5
    return {day: ("train" if i < train_end else "validation" if i < val_end else "test")
            for i, day in enumerate(weeks)}


def make_base(market, day, seed, index, cohort):
    days = list(market)
    previous = days[days.index(day) - 1]
    # Isolate each base RNG so unrelated generation-order changes do not alter it.
    rng = random.Random(f"historical-v{VERSION}:{cohort}:{seed}:{index}:{day}")
    universe = rng.sample(sorted(set(market[previous]) & set(market[day])), 10)
    tickers = rng.sample(universe, 5)
    old = {t: market[previous][t] for t in universe}
    current = {t: market[day][t] for t in universe}
    # Existing positions produce both buys and sells; all targets are equal-weight.
    initial = {t: (CAPITAL_CENTS * rng.randint(300, 3000) // 10000) // old[t]
               for t in rng.sample(tickers, 3)}
    initial = {t: h for t, h in initial.items() if h}
    cash_c = CAPITAL_CENTS - sum(old[t] * h for t, h in initial.items())
    target_bps = rng.randint(9300, 9700)
    orders = {t: (CAPITAL_CENTS * target_bps // 50000) // old[t] - initial.get(t, 0)
              for t in tickers}
    orders = {t: q for t, q in orders.items() if q}
    base_id = f"{cohort}-s{seed}-b{index:03d}"
    base = Episode(
        episode_id=base_id, base_task_id=base_id, date=day, seed=seed,
        update_type="base", universe=universe, plan_tickers=tickers,
        prices={t: dollars(p) for t, p in old.items()}, cash=dollars(cash_c),
        holdings=initial, orders=orders,
        split="pilot" if cohort == "pilot" else split_weeks(market)[day],
        meta={"source": "UCI Dow Jones Index, DOI:10.24432/C5788V",
              "generator_version": VERSION, "prices_before": {t: dollars(p) for t, p in old.items()},
              "prices_before_date": previous, "orders_created_at": previous,
              "observation_time": "after weekly close; offline snapshot repair, not executable fills",
              "initial_cash_cents": cash_c, "initial_holdings": dict(initial),
              "base_value_cents": CAPITAL_CENTS, "target_invested_bps": target_bps,
              "cash_withdrawal_cents": 0, "fills": [], "negative_control": False},
    )
    checked = validate(base, base.orders)
    if not checked.valid:
        raise ValueError(f"Invalid pre-update base {base_id}: {checked.codes}")
    return base, current, rng


def perturb(base, current, rng, week_index):
    episodes = []
    for kind in UPDATE_TYPES:
        ep = Episode.from_dict(copy.deepcopy(base.to_dict()))
        ep.episode_id += f"-{kind}"
        ep.update_type = kind
        ep.prices = {t: dollars(p) for t, p in current.items()}
        if kind == "cash":
            # A modeled withdrawal, not an inferred market event.
            fraction_bps = rng.randint(800, 4000)
            withdrawal = cents(base.cash) * fraction_bps // 10000
            ep.cash = dollars(cents(base.cash) - withdrawal)
            ep.meta.update(cash_withdrawal_cents=withdrawal, cash_withdrawal_bps=fraction_bps)
        elif kind == "unavailable":
            # Predeclared severity schedule; never inspect tool labels or test outcomes.
            n = UNAVAILABLE_COUNTS[(week_index + base.seed) % len(UNAVAILABLE_COUNTS)]
            ep.unavailable = rng.sample(base.plan_tickers, n) if n < 10 else list(base.universe)
            ep.meta.update(unavailable_count=n, negative_control=(n == 10))
        elif kind == "partial_exec":
            cash_c = cents(base.cash)
            chosen = rng.sample(sorted(base.orders), min(rng.randint(1, 3), len(base.orders)))
            # Fill sells first so intermediate cash cannot become negative.
            for t in sorted(chosen, key=lambda ticker: (base.orders[ticker] > 0, ticker)):
                order = base.orders[t]
                qty = abs(order) * rng.randint(2000, 8000) // 10000
                slippage_bps = rng.randint(0, 1200)
                direction = 1 if order > 0 else -1
                price_c = (cents(base.meta["prices_before"][t]) *
                           (10000 + direction * slippage_bps) + 5000) // 10000
                # Fund a buy with the then-available cash, including its rounded fee.
                if direction > 0:
                    qty = min(qty, cash_c // price_c)
                    while qty and price_c * qty + fee(price_c, qty) > cash_c:
                        qty -= 1
                if not qty:
                    continue
                signed = direction * qty
                commission = fee(price_c, qty)
                cash_c -= price_c * signed + commission
                ep.executed[t] = signed
                ep.holdings[t] = ep.holdings.get(t, 0) + signed
                ep.meta["fills"].append({"ticker": t, "shares": signed,
                                         "price_cents": price_c, "fee_cents": commission,
                                         "adverse_slippage_bps": slippage_bps})
            ep.holdings = {t: h for t, h in ep.holdings.items() if h}
            ep.cash = dollars(cash_c)
        episodes.append(ep)
    return episodes


def generate(market, pilot=False):
    weeks = list(market)[1:]
    result = []
    if pilot:
        # Ten separate bases on the first five training weeks, covering every regime.
        schedule = [(PILOT_SEED, i, weeks[i % 5]) for i in range(10)]
        cohort = "pilot"
    else:
        if len(weeks) != 24:
            raise ValueError("Version 1 protocol requires the pinned 24 usable observation weeks")
        # One base in every usable week plus an extra early training base per seed.
        schedule = [(seed, i, day) for seed in FORMAL_SEEDS
                    for i, day in enumerate(weeks + [weeks[seed]])]
        cohort = "formal"
    for seed, index, day in schedule:
        base, current, rng = make_base(market, day, seed, index, cohort)
        result.extend(perturb(base, current, rng, weeks.index(day)))
    return sorted(result, key=lambda ep: (ep.date, ep.seed, ep.base_task_id, ep.update_type))


def audit(episodes, market, pilot=False):
    """Check the external Episode contract and independently reconcile account state."""
    expected_n = 40 if pilot else 300
    if len(episodes) != expected_n or len({ep.episode_id for ep in episodes}) != expected_n:
        raise ValueError("Wrong episode count or duplicate IDs")
    expected_splits = split_weeks(market)
    families, week_splits = defaultdict(list), defaultdict(set)
    codes, originals, controls = Counter(), Counter(), Counter()
    for ep in episodes:
        families[ep.base_task_id].append(ep)
        week_splits[ep.date].add(ep.split)
        if (len(ep.universe) != 10 or len(set(ep.universe)) != 10 or
                len(ep.plan_tickers) != 5 or len(set(ep.plan_tickers)) != 5 or
                not set(ep.plan_tickers) <= set(ep.universe)):
            raise ValueError(f"Invalid stock universe in {ep.episode_id}")
        before_date = list(market)[list(market).index(ep.date) - 1]
        if ep.meta["prices_before_date"] != before_date or ep.meta["orders_created_at"] != before_date:
            raise ValueError("Incorrect historical lag")
        for t in ep.universe:
            if (cents(ep.prices[t]) != market[ep.date][t] or
                    cents(ep.meta["prices_before"][t]) != market[before_date][t]):
                raise ValueError("Prices do not match historical observations")
        if ep.split != ("pilot" if pilot else expected_splits[ep.date]):
            raise ValueError("Split disagrees with fixed chronological week assignment")
        if set(ep.prices) != set(ep.universe) or not set(ep.unavailable) <= set(ep.universe):
            raise ValueError("Missing or extraneous prices/availability")
        for value in [ep.cash, *ep.prices.values(), *ep.meta["prices_before"].values()]:
            if Decimal(str(value)) * 100 != cents(value):
                raise ValueError("Money is not cent-exact")
        if ep.cash < 0 or any(type(h) is not int or h < 0 for h in ep.holdings.values()):
            raise ValueError("Invalid current account state")
        if any(type(q) is not int for q in [*ep.orders.values(), *ep.executed.values()]):
            raise ValueError("Noninteger shares")
        cash_c = ep.meta["initial_cash_cents"] - ep.meta["cash_withdrawal_cents"]
        holdings = dict(ep.meta["initial_holdings"])
        fills = {}
        for fill in ep.meta["fills"]:
            t, q, p = fill["ticker"], fill["shares"], fill["price_cents"]
            if t in fills or not q or q * ep.orders[t] <= 0 or abs(q) > abs(ep.orders[t]):
                raise ValueError("Execution exceeds or reverses original order")
            expected_fee = (p * abs(q) + 999) // 1000
            if fill["fee_cents"] != expected_fee:
                raise ValueError("Incorrect execution fee")
            cash_c -= p * q + expected_fee
            if cash_c < 0:
                raise ValueError("Negative intermediate execution cash")
            holdings[t] = holdings.get(t, 0) + q
            fills[t] = q
        if (cash_c != cents(ep.cash) or fills != ep.executed or
                {t: h for t, h in holdings.items() if h} != ep.holdings):
            raise ValueError("Execution/cash/holdings do not reconcile")
        original = Episode.from_dict(copy.deepcopy(ep.to_dict()))
        original.prices = dict(ep.meta["prices_before"])
        original.cash = dollars(ep.meta["initial_cash_cents"])
        original.holdings = dict(ep.meta["initial_holdings"])
        original.executed, original.unavailable = {}, []
        if not validate(original, original.orders).valid:
            raise ValueError("Pre-update plan was invalid")
        checked = validate(ep, ep.orders)
        originals["valid" if checked.valid else "invalid"] += 1
        codes.update(checked.codes)
        if ep.meta["negative_control"]:
            if set(ep.unavailable) != set(ep.universe):
                raise ValueError("Incorrect negative control marker")
            controls[ep.split] += 1
    for family in families.values():
        if (len(family) != 4 or {ep.update_type for ep in family} != set(UPDATE_TYPES) or
                len({(ep.date, ep.seed, ep.split) for ep in family}) != 1):
            raise ValueError("Broken base-task family")
        reference = family[0]
        for ep in family[1:]:
            for field in ("universe", "plan_tickers", "orders", "prices"):
                if getattr(ep, field) != getattr(reference, field):
                    raise ValueError(f"Related variants changed base field {field}")
            for field in ("prices_before", "initial_holdings", "initial_cash_cents"):
                if ep.meta[field] != reference.meta[field]:
                    raise ValueError("Related variants changed initial state")
    if any(len(splits) != 1 for splits in week_splits.values()):
        raise ValueError("Observation week crosses splits")
    split_names = ("pilot",) if pilot else ("train", "validation", "test")
    return {"episodes": len(episodes), "base_tasks": len(families),
            "seeds": dict(sorted(Counter(str(ep.seed) for ep in episodes).items())),
            "updates": dict(sorted(Counter(ep.update_type for ep in episodes).items())),
            "splits": {s: {"episodes": sum(ep.split == s for ep in episodes),
                           "weeks": sorted(day for day, values in week_splits.items() if s in values)}
                       for s in split_names},
            "original_plans": dict(originals), "original_violation_counts": dict(sorted(codes.items())),
            "explicit_all_unavailable_controls": dict(sorted(controls.items())),
            "checks": "IDs, families, lagged historical prices, split boundaries, cent arithmetic, "
                      "executed shares, per-fill fees, cash/holdings reconciliation and valid pre-update plans passed"}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/source/dow_jones_index.data"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    if sha256(args.source) != SOURCE_SHA256:
        raise ValueError("Source hash differs from pinned UCI data; do not silently change the cohort")
    market = load_market(args.source)
    formal, pilot = generate(market), generate(market, pilot=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, episodes in (("episodes.jsonl", formal), ("pilot_episodes.jsonl", pilot)):
        save_episodes(episodes, args.out / filename)
        if load_episodes(args.out / filename) != episodes:
            raise ValueError("Episode JSONL round-trip changed data")
    columns = ["episode_id", "base_task_id", "date", "seed", "split"]
    with (args.out / "splits.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows({c: getattr(ep, c) for c in columns} for ep in formal)
    report = {"formal": audit(formal, market), "pilot": audit(pilot, market, pilot=True)}
    write_json(args.out / "validation_report.json", report)
    outputs = ("episodes.jsonl", "pilot_episodes.jsonl", "splits.csv", "validation_report.json")
    manifest = {
        "generator_version": VERSION, "command": "python -m planrepair.generate",
        "source": {"url": SOURCE_URL, "file": "dow_jones_index.data", "sha256": SOURCE_SHA256,
                   "doi": "10.24432/C5788V", "license": "CC BY 4.0", "rows": sum(map(len, market.values())),
                   "stocks": len(set().union(*(set(row) for row in market.values()))),
                   "observation_dates": list(market), "used_columns": ["stock", "date", "close"]},
        "protocol": {"formal_seeds": FORMAL_SEEDS, "base_tasks_per_seed": 25,
                     "updates_per_base": UPDATE_TYPES, "pilot_seed": PILOT_SEED, "pilot_bases": 10,
                     "initial_value_usd": dollars(CAPITAL_CENTS), "target_invested_bps": [9300, 9700],
                     "initial_held_stocks": 3, "initial_position_bps": [300, 3000],
                     "cash_withdrawal_bps": [800, 4000], "partial_fill_fraction_bps": [2000, 8000],
                     "modeled_fill_adverse_slippage_bps": [0, 1200],
                     "unavailable_severity_cycle": UNAVAILABLE_COUNTS,
                     "severity_index": "(observation_week_index + seed) % 5; independent of solver outcomes",
                     "split_rule": "24 usable weeks; first floor(0.6*n), next through floor(0.8*n), rest test",
                     "extra_base_rule": "25th base repeats usable training week seed (0,1,2)",
                     "simulation": "Historical closes only; accounts, withdrawals, fills and availability are synthetic controls",
                     "selection": "No label balancing, no rejection of valid updated plans, no solver-driven resampling",
                     "negative_controls": "All ten unavailable on one of five availability regimes; report separately",
                     "generalization": "Not generated here; reserve compound disturbances for a separate cohort"},
        "outputs_sha256": {name: sha256(args.out / name) for name in outputs},
        "generator_sha256": sha256(Path(__file__)),
    }
    write_json(args.out / "generation_manifest.json", manifest)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
