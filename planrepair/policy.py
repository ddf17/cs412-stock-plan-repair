"""Budgeted repair selection on one live Episode; no labels or cached outcomes."""
from __future__ import annotations

from time import perf_counter

from .config import LABEL_NO_SUCCESS, TOOL_ORDER
from .episode import Episode
from .tools import TOOLS
from .validator import order_change, validate

POLICIES = ("no_repair", "majority", "sequence", "direct_r3", "cash_rule", "classifier")


def run_policy(ep: Episode, policy, model, majority, budget_s):
    """Return the decision and trace. A candidate must finish validation by the deadline."""
    start = perf_counter()
    deadline = start + budget_s
    original = validate(ep, ep.orders)
    selected = ""
    attempts = []
    accepted = None
    accepted_tool = ""
    selector_start = perf_counter()
    if original.valid:
        reason = "already_valid"
    elif policy == "no_repair":
        reason = "no_repair"
    else:
        if policy == "classifier":
            selected = model.predict(ep)
        elif policy == "cash_rule":
            selected = "R1" if original.codes == ["NEGATIVE_CASH"] else "R3"
        else:
            selected = {"majority": majority, "sequence": "R1", "direct_r3": "R3"}[policy]
        reason = "tools_exhausted"
    selector_end = perf_counter()

    if selected:
        first = "R3" if selected == LABEL_NO_SUCCESS else selected
        sequence = (first, *(tool for tool in TOOL_ORDER if tool != first))
        for name in sequence:
            tool_start = perf_counter()
            remaining = deadline - tool_start
            if remaining <= 0:
                reason = "deadline"
                break
            output = TOOLS[name](ep, remaining)
            tool_end = perf_counter()
            checked = validate(ep, output.orders) if output.orders is not None else None
            end = perf_counter()
            on_time = end <= deadline
            valid = bool(checked and checked.valid)
            success = valid and on_time and output.status == "ok"
            attempts.append(dict(tool=name, remaining_s=remaining, tool_s=tool_end-tool_start,
                                 validation_s=end-tool_end, elapsed_s=end-start, status=output.status,
                                 solver_status=output.info.get("solver_status"), valid=valid,
                                 codes=checked.codes if checked else [], on_time=on_time,
                                 accepted=success, orders=output.orders))
            if success:
                reason, accepted_tool, accepted = "repaired", name, output.orders
                break
            if not on_time:
                reason = "deadline"
                break
        # Stop the decision clock at the final validation, or at expiration if the next call was skipped.
        finish = end if attempts and reason != "deadline" else perf_counter()
    else:
        finish = selector_end

    # Change scoring and trace serialization are offline measurements.
    result = dict(original_valid=original.valid, original_codes=";".join(original.codes),
                  selected=selected, accepted_tool=accepted_tool, reason=reason,
                  repaired=accepted is not None, calls=len(attempts), elapsed_ms=(finish-start)*1000,
                  selector_ms=(selector_end-selector_start)*1000, over_budget=finish > deadline,
                  any_tool_timeout=any(a["status"] == "timeout" for a in attempts),
                  order_change=order_change(ep, accepted)[0] if accepted is not None else None)
    return result, attempts
