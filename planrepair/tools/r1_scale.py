"""R1: scale the original remaining orders.

- Remaining orders on unavailable / out-of-universe tickers are dropped.
- Remaining BUYS are multiplied by one common factor s (shares floored);
  remaining SELLS are kept as planned.
- s is searched on a 0.01 grid from 1.0 down to 0 (largest feasible s wins).
  R1 only scales DOWN: it is the cheap "not enough cash" fix. Scaling up
  would let R1 also absorb unavailable stocks and blur the R1/R2 labels.
- If no s passes the internal check, the candidate at the largest s with
  non-negative cash is returned and the validator reports why it fails.
"""
from __future__ import annotations

import math
import time

from ..episode import Episode
from ._common import Book, RepairOutput

S_MAX = 1.0
STEP = 0.01


def repair(ep: Episode, time_limit: float = 1.0) -> RepairOutput:
    t0 = time.perf_counter()
    book = Book(ep)
    base = {t: q for t, q in book.rem0.items() if ep.is_tradable(t)}
    buys = {t: q for t, q in base.items() if q > 0}
    sells = {t: q for t, q in base.items() if q < 0}

    n = round(S_MAX / STEP)
    grid = [i * STEP for i in range(n, -1, -1)]

    fallback = None
    for s in grid:
        if time.perf_counter() - t0 > time_limit:
            return RepairOutput("R1", "timeout", None, "grid search exceeded time limit")
        x = dict(sells)
        for t, q in buys.items():
            x[t] = math.floor(q * s + 1e-9)
        if book.quick_ok(x):
            return RepairOutput("R1", "ok", book.full_orders(x), f"scale={s:.2f}", {"scale": s})
        if book.cash_after(x) >= 0 and (fallback is None or s > fallback[0]):
            fallback = (s, x)

    if fallback is None:  # even s=0 overspends (e.g. fees on sells cannot be the cause)
        fallback = (0.0, dict(sells))
    s, x = fallback
    return RepairOutput("R1", "ok", book.full_orders(x),
                        f"no feasible scale; returning scale={s:.2f}", {"scale": s, "feasible": False})
