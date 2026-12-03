"""Independent plan validator.

Deliberately does NOT import anything from planrepair.tools: every tool's
output, and the original plan, is checked by this one piece of code.

A plan is a dict {ticker: signed shares} giving the FULL order for the week,
including the part that has already been executed (same convention as
Episode.orders). Missing tickers mean 0.

Checks (violation codes):
  NON_INTEGER        an order quantity is not an integer
  MISSING_PRICE      a held / traded ticker has no price
  EXECUTED_CHANGED   an executed fill is reduced or reversed
  OUTSIDE_UNIVERSE   trading a ticker outside the allowed universe
  UNAVAILABLE_TRADE  trading a ticker that is unavailable this week
  NEGATIVE_HOLDING   final shares < 0 (no shorting)
  NEGATIVE_CASH      final cash < 0 after 0.1% fees (rounded up per order)
  CONCENTRATION      a stock > 35% of the fixed pre-repair portfolio value
  UNDER_INVESTED     stock value < 90% of the fixed pre-repair portfolio value

Fixed pre-repair portfolio value V0 = cash + sum(holdings * updated price),
computed once from the episode and shared by all tools.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from .config import FEE_DEN, FEE_NUM, MAX_WEIGHT_PCT, MIN_INVESTED_PCT
from .episode import Episode


@dataclass
class Violation:
    code: str
    ticker: str | None = None
    amount: float | None = None   # deficit in $, weight, ratio, ... (see code)
    detail: str = ""


@dataclass
class ValidationResult:
    valid: bool
    violations: list[Violation] = field(default_factory=list)
    portfolio_value: float = 0.0          # V0, dollars
    final_cash: float | None = None
    final_holdings: dict[str, int] | None = None
    fees: float | None = None
    invested_ratio: float | None = None
    max_weight: float | None = None

    @property
    def codes(self) -> list[str]:
        return sorted({v.code for v in self.violations})

    def to_dict(self) -> dict:
        d = asdict(self)
        d["codes"] = self.codes
        return d


def _cents(x: float) -> int:
    return int(round(float(x) * 100))


def _fee_cents(price_c: int, qty: int) -> int:
    n = price_c * abs(qty) * FEE_NUM
    return -(-n // FEE_DEN)  # ceil division


def _as_int(v) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and math.isfinite(v) and v.is_integer():
        return int(v)
    return None


def portfolio_value_cents(ep: Episode) -> int:
    return _cents(ep.cash) + sum(q * _cents(ep.prices[t]) for t, q in ep.holdings.items() if q)


def validate(ep: Episode, orders: dict | None) -> ValidationResult:
    orders = orders or {}
    viol: list[Violation] = []

    # 1. integer shares
    new: dict[str, int] = {}
    for t, q in orders.items():
        qi = _as_int(q)
        if qi is None:
            viol.append(Violation("NON_INTEGER", t, None, f"quantity={q!r}"))
        elif qi != 0:
            new[t] = qi
    if viol:
        return ValidationResult(False, viol)

    executed = {t: int(q) for t, q in ep.executed.items() if int(q) != 0}
    holdings = {t: int(q) for t, q in ep.holdings.items() if int(q) != 0}
    universe = set(ep.universe)
    unavailable = set(ep.unavailable)

    rem = {}
    for t in set(new) | set(executed):
        r = new.get(t, 0) - executed.get(t, 0)
        if r:
            rem[t] = r

    # 2. prices
    price_c = {}
    for t in set(holdings) | set(rem):
        p = ep.prices.get(t)
        if p is None or not math.isfinite(float(p)) or float(p) <= 0:
            viol.append(Violation("MISSING_PRICE", t))
        else:
            price_c[t] = _cents(p)
    if viol:
        return ValidationResult(False, viol)

    V0 = _cents(ep.cash) + sum(q * price_c[t] for t, q in holdings.items())

    # 3. executed part must stay
    for t, e in executed.items():
        q = new.get(t, 0)
        if (e > 0 and q < e) or (e < 0 and q > e):
            viol.append(Violation("EXECUTED_CHANGED", t, q - e, f"executed={e}, new order={q}"))

    # 4. universe / availability
    for t, r in rem.items():
        if t not in universe:
            viol.append(Violation("OUTSIDE_UNIVERSE", t, r))
        elif t in unavailable:
            viol.append(Violation("UNAVAILABLE_TRADE", t, r))

    # 5. final holdings and cash
    final_h = dict(holdings)
    for t, r in rem.items():
        final_h[t] = final_h.get(t, 0) + r
    for t, q in final_h.items():
        if q < 0:
            viol.append(Violation("NEGATIVE_HOLDING", t, q))
    fees_c = sum(_fee_cents(price_c[t], r) for t, r in rem.items())
    cash_c = _cents(ep.cash) - sum(price_c[t] * r for t, r in rem.items()) - fees_c
    if cash_c < 0:
        viol.append(Violation("NEGATIVE_CASH", None, -cash_c / 100, "deficit in $"))

    # 6. concentration and investment ratio (vs fixed V0)
    max_w = 0.0
    invested_c = 0
    for t, q in final_h.items():
        val = q * price_c[t]
        invested_c += val
        if V0 > 0:
            w = val / V0
            max_w = max(max_w, w)
        if 100 * val > MAX_WEIGHT_PCT * V0:
            viol.append(Violation("CONCENTRATION", t, val / V0 if V0 else math.inf))
    inv_ratio = invested_c / V0 if V0 > 0 else 0.0
    if 100 * invested_c < MIN_INVESTED_PCT * V0:
        viol.append(Violation("UNDER_INVESTED", None, inv_ratio))

    return ValidationResult(
        valid=not viol,
        violations=viol,
        portfolio_value=V0 / 100,
        final_cash=cash_c / 100,
        final_holdings={t: q for t, q in final_h.items() if q},
        fees=fees_c / 100,
        invested_ratio=inv_ratio,
        max_weight=max_w,
    )


def order_change(ep: Episode, orders: dict | None) -> tuple[float, int]:
    """(change magnitude, number of tickers whose order changed).

    Magnitude = sum |new - original| * updated price / V0 (README section 4).
    """
    orders = orders or {}
    V0 = portfolio_value_cents(ep)
    total = 0
    n = 0
    for t in set(orders) | set(ep.orders):
        d = int(orders.get(t, 0)) - int(ep.orders.get(t, 0))
        if d:
            n += 1
            total += abs(d) * _cents(ep.prices[t])
    return (total / V0 if V0 else math.inf), n
