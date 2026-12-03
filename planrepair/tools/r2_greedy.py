"""R2: greedy re-allocation inside the original 5 plan tickers.

Works on the remaining trade x[t] for t in plan_tickers that are tradable.
1. Start from the original remaining orders; clip each to its bounds
   (fixes concentration, over-selling, and reversed executed fills).
2. Cash: while cash < 0, cut the largest remaining buy (then sell more of the
   largest holding) by just enough shares to cover the deficit.
3. Investment: while invested < 90%, buy the ticker with the most headroom
   under the 35% cap, only as many shares as needed and affordable.
Holdings outside the plan tickers are never touched.
"""
from __future__ import annotations

import time

from ..episode import Episode
from ._common import Book, RepairOutput, fee_cents

MAX_STEPS = 1000


def repair(ep: Episode, time_limit: float = 1.0) -> RepairOutput:
    t0 = time.perf_counter()
    book = Book(ep)
    tickers = [t for t in ep.plan_tickers if ep.is_tradable(t) and t in book.pc]
    bounds = {t: book.bounds(t) for t in tickers}
    bad = [t for t, (lo, hi) in bounds.items() if lo > hi]
    if bad:
        return RepairOutput("R2", "infeasible", None, f"no valid quantity for {bad}")

    x = {t: min(max(book.rem0.get(t, 0), bounds[t][0]), bounds[t][1]) for t in tickers}

    def timed_out() -> bool:
        return time.perf_counter() - t0 > time_limit

    # --- 2. cash repair ---
    for _ in range(MAX_STEPS):
        deficit = -book.cash_after(x)
        if deficit <= 0:
            break
        if timed_out():
            return RepairOutput("R2", "timeout", None, "cash repair exceeded time limit")
        cand = [t for t in tickers if x[t] > max(bounds[t][0], 0)]           # cut buys first
        if not cand:
            cand = [t for t in tickers if x[t] > bounds[t][0]]              # then sell more
        if not cand:
            break
        t = max(cand, key=lambda u: (x[u] + book.holdings.get(u, 0)) * book.pc[u])
        floor_ = max(bounds[t][0], 0) if x[t] > 0 else bounds[t][0]
        k = min(-(-deficit // book.pc[t]), x[t] - floor_)
        x[t] -= max(k, 1)

    # --- 3. investment repair ---
    need_c = book.min_invested()
    blocked: set[str] = set()
    for _ in range(MAX_STEPS):
        gap = need_c - book.invested_after(x)
        if gap <= 0:
            break
        if timed_out():
            return RepairOutput("R2", "timeout", None, "investment repair exceeded time limit")
        cash = book.cash_after(x)
        cand = [t for t in tickers if x[t] < bounds[t][1] and t not in blocked]
        if not cand or cash <= 0:
            break
        t = max(cand, key=lambda u: (bounds[u][1] - x[u]) * book.pc[u])
        p = book.pc[t]
        k = min(-(-gap // p), bounds[t][1] - x[t])
        # shrink k until affordable (account for the fee change on this ticker)
        old_cost = p * x[t] + fee_cents(p, x[t])
        while k > 0 and (p * (x[t] + k) + fee_cents(p, x[t] + k)) - old_cost > cash:
            k -= 1
        if k <= 0:
            blocked.add(t)
            continue
        x[t] += k

    x = {t: q for t, q in x.items() if q}
    return RepairOutput("R2", "ok", book.full_orders(x), "", {"feasible": book.quick_ok(x)})
