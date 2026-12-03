"""TOY episode generator - a stand-in until Dadi's simulator on the UCI data exists.

Prices are random, not historical. Use only to develop/test the tools and the
labelling pipeline; never report results from these episodes.

Usage:
    python -m planrepair.toy --n-base 10 --seed 0 --out data/toy_episodes.jsonl
(n-base base tasks x 4 update types)
"""
from __future__ import annotations

import argparse
import random
from datetime import date, timedelta

from .episode import Episode, save_episodes
from .validator import validate

DJIA = ["AA", "AXP", "BA", "BAC", "CAT", "CSCO", "CVX", "DD", "DIS", "GE", "HD", "HPQ",
        "IBM", "INTC", "JNJ", "JPM", "KO", "KRFT", "MCD", "MMM", "MRK", "MSFT", "PFE",
        "PG", "T", "TRV", "UTX", "VZ", "WMT", "XOM"]
UPDATE_TYPES = ("price", "cash", "unavailable", "partial_exec")


def _r2(x: float) -> float:
    return round(x, 2)


def make_base(rng: random.Random, base_id: str, day: str, seed: int) -> Episode:
    while True:
        universe = rng.sample(DJIA, 10)
        plan = universe[:5]
        prices = {t: _r2(rng.uniform(10, 120)) for t in universe}
        V = 100_000.0
        holdings = {}
        if rng.random() < 0.5:  # start with some existing positions in plan stocks
            for t in rng.sample(plan, 2):
                holdings[t] = int(rng.uniform(0.05, 0.15) * V / prices[t])
        cash = _r2(V - sum(q * prices[t] for t, q in holdings.items()))
        w = [rng.uniform(0.8, 1.2) for _ in plan]
        target_total = rng.uniform(0.92, 0.97)
        w = [target_total * x / sum(w) for x in w]
        orders = {}
        for t, wt in zip(plan, w):
            q = int(wt * V / prices[t]) - holdings.get(t, 0)
            if q:
                orders[t] = q
        ep = Episode(base_id, base_id, day, seed, "base", universe, plan, prices, cash,
                     holdings, orders, split="toy")
        if validate(ep, ep.orders).valid:
            return ep


def perturb(base: Episode, kind: str, rng: random.Random) -> Episode:
    d = base.to_dict()
    d["episode_id"] = f"{base.base_task_id}-{kind}"
    d["update_type"] = kind
    d["prices"] = dict(base.prices)
    d["holdings"] = dict(base.holdings)
    if kind == "price":
        for t in base.plan_tickers:
            d["prices"][t] = _r2(base.prices[t] * rng.uniform(0.85, 1.20))
    elif kind == "cash":
        d["cash"] = _r2(base.cash * rng.uniform(0.70, 0.97))
    elif kind == "unavailable":
        buys = [t for t, q in base.orders.items() if q > 0] or base.plan_tickers
        d["unavailable"] = rng.sample(buys, rng.choice([1, 1, 2]))
    elif kind == "partial_exec":
        executed = {}
        cash = base.cash
        for t in rng.sample(list(base.orders), min(2, len(base.orders))):
            q = int(base.orders[t] * rng.uniform(0.3, 0.7))
            if not q:
                continue
            fill_px = base.prices[t] * rng.uniform(1.02, 1.12)   # adverse slippage
            cost = q * fill_px
            cash -= cost + abs(cost) * 0.001
            executed[t] = q
            d["holdings"][t] = d["holdings"].get(t, 0) + q
        for t in base.plan_tickers:
            if t not in executed:
                d["prices"][t] = _r2(base.prices[t] * rng.uniform(0.95, 1.10))
        d["executed"] = executed
        d["cash"] = _r2(cash)
    else:
        raise ValueError(kind)
    return Episode.from_dict(d)


def generate(n_base: int, seed: int) -> list[Episode]:
    rng = random.Random(seed)
    start = date(2011, 1, 7)
    eps = []
    for i in range(n_base):
        day = (start + timedelta(weeks=i % 24)).isoformat()
        base = make_base(rng, f"toy-s{seed}-b{i:03d}", day, seed)
        eps.extend(perturb(base, k, rng) for k in UPDATE_TYPES)
    return eps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-base", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/toy_episodes.jsonl")
    args = ap.parse_args(argv)
    eps = generate(args.n_base, args.seed)
    save_episodes(eps, args.out)
    print(f"wrote {len(eps)} toy episodes to {args.out}")


if __name__ == "__main__":
    main()
