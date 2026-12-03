"""R3: CP-SAT re-plan over the full allowed universe (10 tickers).

Variables: remaining trade x[t] for every tradable universe ticker.
Constraints (integer cents, identical to the validator):
  - holdings stay >= 0, executed fills are not reversed
  - final shares * price <= 35% * V0
  - cash - sum(price * x) - sum(fee) >= 0, fee[t] = ceil(0.1% * price * |x[t]|)
  - sum(final holdings value) >= 90% * V0
Objective: minimise sum price * |x[t] - original_remaining[t]| (order change).

Status: OPTIMAL/FEASIBLE -> ok (a valid repair need not be proven optimal;
solver_status is recorded), INFEASIBLE -> infeasible (proven),
UNKNOWN -> timeout (NOT proof of infeasibility).
"""
from __future__ import annotations

import time

from ortools.sat.python import cp_model

from ..config import FEE_DEN, FEE_NUM, MAX_WEIGHT_PCT, MIN_INVESTED_PCT
from ..episode import Episode
from ._common import Book, RepairOutput

NUM_WORKERS = 1      # keep runs reproducible and comparable across machines
RANDOM_SEED = 0
# Adding total fees as a tie-breaker gives the same order change on the toy
# pilot but makes optimality proofs ~50x slower (median 5s vs 0.09s), so it is off.
FEE_TIEBREAK = False
# Share of the time limit given to the solver; the rest covers model building
# and validation so that a FEASIBLE answer still lands inside the limit.
SOLVER_BUDGET = 0.9


def repair(ep: Episode, time_limit: float = 1.0) -> RepairOutput:
    t0 = time.perf_counter()
    book = Book(ep)
    V0 = book.V0

    # Holdings that cannot be traded are constants; check them up front.
    const_value = 0
    for t, h in book.holdings.items():
        if not ep.is_tradable(t):
            v = h * book.pc[t]
            const_value += v
            if 100 * v > MAX_WEIGHT_PCT * V0:
                return RepairOutput("R3", "infeasible", None, f"untradable holding {t} exceeds cap")

    m = cp_model.CpModel()
    x, fee, dev = {}, {}, {}
    for t in sorted(t for t in ep.universe if ep.is_tradable(t) and t in book.pc):
        lo, hi = book.bounds(t)
        if lo > hi:
            return RepairOutput("R3", "infeasible", None, f"no valid quantity for {t}")
        p = book.pc[t]
        r = book.rem0.get(t, 0)
        big = max(abs(lo), abs(hi))
        x[t] = m.NewIntVar(lo, hi, f"x_{t}")
        a = m.NewIntVar(0, big, f"abs_{t}")
        m.AddAbsEquality(a, x[t])
        fee[t] = m.NewIntVar(0, -(-p * big * FEE_NUM // FEE_DEN), f"fee_{t}")
        m.Add(FEE_DEN * fee[t] >= FEE_NUM * p * a)
        dev[t] = m.NewIntVar(0, big + abs(r), f"dev_{t}")
        m.AddAbsEquality(dev[t], x[t] - r)

    if not x:
        return RepairOutput("R3", "infeasible", None, "no tradable tickers")

    m.Add(sum(book.pc[t] * x[t] for t in x) + sum(fee.values()) <= book.cash_c)
    invested = const_value + sum(book.pc[t] * (book.holdings.get(t, 0) + x[t]) for t in x)
    m.Add(100 * invested >= MIN_INVESTED_PCT * V0)

    change = sum(book.pc[t] * dev[t] for t in x)
    if FEE_TIEBREAK:
        m.Minimize(1000 * change + sum(fee.values()))
    else:
        m.Minimize(change)

    solver = cp_model.CpSolver()
    remaining = SOLVER_BUDGET * float(time_limit) - (time.perf_counter() - t0)
    solver.parameters.max_time_in_seconds = max(remaining, 0.01)
    solver.parameters.num_workers = NUM_WORKERS
    solver.parameters.random_seed = RANDOM_SEED
    status = solver.Solve(m)
    name = solver.StatusName(status)
    info = {"solver_status": name, "wall_time": solver.WallTime()}

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        sol = {t: solver.Value(v) for t, v in x.items()}
        sol = {t: q for t, q in sol.items() if q}
        msg = "" if status == cp_model.OPTIMAL else "feasible, optimality not proven"
        return RepairOutput("R3", "ok", book.full_orders(sol), msg, info)
    if status == cp_model.INFEASIBLE:
        return RepairOutput("R3", "infeasible", None, "proven infeasible", info)
    if status == cp_model.UNKNOWN:
        return RepairOutput("R3", "timeout", None, "no solution within time limit", info)
    return RepairOutput("R3", "error", None, name, info)
