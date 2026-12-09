from types import SimpleNamespace

import pytest

from planrepair import policy
from planrepair.episode import Episode
from planrepair.tools._common import RepairOutput


def example(cash=9000):
    tickers = list("ABCDE")
    return Episode("e", "b", "2011-06-03", 0, "cash", tickers, tickers,
                   dict.fromkeys(tickers, 10), cash, {}, dict.fromkeys(tickers, 190))


@pytest.mark.parametrize("selected,expected", [
    ("R2", ["R2", "R1", "R3"]), ("no_success", ["R3", "R1", "R2"]),
])
def test_policy_fallback_shares_budget_and_never_repeats(monkeypatch, selected, expected):
    clock = [0.]
    monkeypatch.setattr(policy, "perf_counter", lambda: clock[0])
    def refuse(ep, limit):
        clock[0] += .1
        return RepairOutput("", "timeout", None)
    monkeypatch.setattr(policy, "TOOLS", dict.fromkeys(policy.TOOL_ORDER, refuse))
    result, trace = policy.run_policy(example(), "classifier", SimpleNamespace(predict=lambda ep: selected),
                                      "R1", 1.)
    assert [a["tool"] for a in trace] == expected
    assert [a["remaining_s"] for a in trace] == pytest.approx([1., .9, .8])
    assert result["any_tool_timeout"] and not result["repaired"]


def test_late_valid_result_rejected(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(policy, "perf_counter", lambda: clock[0])
    def slow(ep, limit):
        clock[0] += limit + .001
        return RepairOutput("R1", "ok", dict.fromkeys(ep.plan_tickers, 165))
    monkeypatch.setitem(policy.TOOLS, "R1", slow)
    result, trace = policy.run_policy(example(), "cash_rule", None, "R1", .1)
    assert trace[0]["valid"] and not trace[0]["accepted"]
    assert result["reason"] == "deadline" and result["calls"] == 1 and result["over_budget"]


def test_selector_time_is_charged_and_valid_episodes_bypass(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(policy, "perf_counter", lambda: clock[0])
    def predict(ep):
        clock[0] += .002
        return "R1"
    model = SimpleNamespace(predict=predict)
    result, trace = policy.run_policy(example(), "classifier", model, "R1", .001)
    assert not trace and result["reason"] == "deadline" and result["selector_ms"] == 2
    result, trace = policy.run_policy(example(10000), "classifier", None, "R1", .001)
    assert not trace and result["reason"] == "already_valid"
