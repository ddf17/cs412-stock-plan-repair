"""Arithmetic helpers shared by the repair tools (NOT used by the validator).

Every tool reasons about the REMAINING trade x[t] = new_order[t] - executed[t]
and returns the FULL new order executed[t] + x[t].
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..config import FEE_DEN, FEE_NUM, MAX_WEIGHT_PCT, MIN_INVESTED_PCT
from ..episode import Episode


@dataclass
class RepairOutput:
    tool: str
    status: str                     # ok | infeasible | timeout | error
    orders: dict[str, int] | None   # full new plan (executed part included) or None
    message: str = ""
    info: dict = field(default_factory=dict)


def cents(x: float) -> int:
    return int(round(float(x) * 100))


def fee_cents(price_c: int, qty: int) -> int:
    n = price_c * abs(qty) * FEE_NUM
    return -(-n // FEE_DEN)


class Book:
    """Pre-computed integer view of an episode."""

    def __init__(self, ep: Episode):
        self.ep = ep
        self.holdings = {t: int(q) for t, q in ep.holdings.items() if int(q)}
        self.executed = {t: int(q) for t, q in ep.executed.items() if int(q)}
        tickers = set(ep.universe) | set(self.holdings) | set(self.executed) | set(ep.orders)
        self.pc = {t: cents(ep.prices[t]) for t in tickers if t in ep.prices}
        self.cash_c = cents(ep.cash)
        self.V0 = self.cash_c + sum(q * self.pc[t] for t, q in self.holdings.items())
        self.rem0 = ep.remaining_original()

    def cap_shares(self, t: str) -> int:
        """Max final shares of t under the concentration cap."""
        return (MAX_WEIGHT_PCT * self.V0) // (100 * self.pc[t])

    def bounds(self, t: str) -> tuple[int, int]:
        """Bounds on the remaining trade x[t] for a tradable ticker.

        lo: cannot sell more than held; cannot reverse an executed buy.
        hi: cannot exceed the cap; cannot reverse an executed sell.
        Returns lo > hi if the ticker alone makes the plan infeasible.
        """
        h = self.holdings.get(t, 0)
        e = self.executed.get(t, 0)
        lo = -h
        hi = self.cap_shares(t) - h
        if e > 0:
            lo = max(lo, 0)
        if e < 0:
            hi = min(hi, 0)
        return lo, hi

    def cash_after(self, x: dict[str, int]) -> int:
        spent = sum(self.pc[t] * q + fee_cents(self.pc[t], q) for t, q in x.items() if q)
        return self.cash_c - spent

    def invested_after(self, x: dict[str, int]) -> int:
        final = dict(self.holdings)
        for t, q in x.items():
            final[t] = final.get(t, 0) + q
        return sum(q * self.pc[t] for t, q in final.items())

    def min_invested(self) -> int:
        """Smallest invested value (cents) that satisfies the 90% rule."""
        return -(-MIN_INVESTED_PCT * self.V0 // 100)

    def full_orders(self, x: dict[str, int]) -> dict[str, int]:
        out = dict(self.executed)
        for t, q in x.items():
            out[t] = out.get(t, 0) + q
        return {t: q for t, q in out.items() if q}

    def quick_ok(self, x: dict[str, int]) -> bool:
        """Cheap feasibility check used inside tools (the validator is the judge)."""
        if self.cash_after(x) < 0:
            return False
        if 100 * self.invested_after(x) < MIN_INVESTED_PCT * self.V0:
            return False
        for t, e in self.executed.items():
            q = x.get(t, 0)
            if (e > 0 and q < 0) or (e < 0 and q > 0):
                return False
        final = dict(self.holdings)
        for t, q in x.items():
            final[t] = final.get(t, 0) + q
        for t, q in final.items():
            if q < 0 or 100 * q * self.pc[t] > MAX_WEIGHT_PCT * self.V0:
                return False
        return True
