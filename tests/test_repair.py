import pytest

from planrepair.episode import Episode
from planrepair.label import label_episode
from planrepair.toy import generate
from planrepair.tools import TOOLS
from planrepair.validator import validate

U = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]


def ep(**kw):
    base = dict(
        episode_id="e", base_task_id="b", date="2011-01-07", seed=0, update_type="test",
        universe=U, plan_tickers=U[:5], prices={t: 10.0 for t in U},
        cash=10_000.0, holdings={}, orders={t: 190 for t in U[:5]},
    )
    base.update(kw)
    return Episode(**base)


# ---------------- validator ----------------

def test_valid_plan():
    r = validate(ep(), ep().orders)          # 5 x 1900 = 9500 + 9.5 fee
    assert r.valid, r.codes
    assert r.fees == pytest.approx(9.5)
    assert r.final_cash == pytest.approx(490.5)


def test_fee_rounds_up_per_order():
    e = ep(prices={**{t: 10.0 for t in U}, "A": 10.01}, orders={"A": 1})
    r = validate(e, {"A": 1})
    assert r.fees == pytest.approx(0.02)      # 0.01001 -> 0.02


@pytest.mark.parametrize("orders,code", [
    ({"A": 1.5}, "NON_INTEGER"),
    ({"A": 2000}, "NEGATIVE_CASH"),
    ({"A": -1}, "NEGATIVE_HOLDING"),
    ({"A": 400}, "CONCENTRATION"),
    ({"A": 100}, "UNDER_INVESTED"),
    ({"Z": 1}, "OUTSIDE_UNIVERSE"),
])
def test_violations(orders, code):
    e = ep(prices={**{t: 10.0 for t in U}, "Z": 10.0})
    assert code in validate(e, orders).codes


def test_unavailable_and_executed():
    e = ep(unavailable=["A"], executed={"B": 100}, holdings={"B": 100}, cash=9_000.0)
    r = validate(e, {"A": 10, "B": 50})
    assert {"UNAVAILABLE_TRADE", "EXECUTED_CHANGED"} <= set(r.codes)


# ---------------- tools ----------------

def test_r1_fixes_cash_shock():
    e = ep(cash=9_000.0)
    out = TOOLS["R1"](e, 1.0)
    assert validate(e, out.orders).valid


def test_r1_cannot_fix_unavailable_but_r2_and_r3_can():
    e = ep(unavailable=["A"])
    assert not validate(e, TOOLS["R1"](e, 1.0).orders).valid   # only 4/5 invested
    assert validate(e, TOOLS["R2"](e, 1.0).orders).valid
    assert validate(e, TOOLS["R3"](e, 1.0).orders).valid


def test_r3_proves_infeasible():
    # every ticker unavailable -> cannot reach 90% invested
    e = ep(unavailable=U)
    out = TOOLS["R3"](e, 1.0)
    assert out.status == "infeasible"


def test_r3_respects_executed_fill():
    e = ep(executed={"A": 100}, holdings={"A": 100}, cash=8_000.0, prices={**{t: 10.0 for t in U}, "B": 30.0})
    out = TOOLS["R3"](e, 1.0)
    assert validate(e, out.orders).valid
    assert out.orders["A"] >= 100


@pytest.mark.parametrize("name", ["R1", "R2", "R3"])
def test_tools_agree_with_validator_on_toy(name):
    """A tool that claims internal feasibility must pass the independent validator."""
    for e in generate(8, seed=1):
        out = TOOLS[name](e, 2.0)
        if out.status == "ok" and out.info.get("feasible", True):
            assert validate(e, out.orders).valid, (name, e.episode_id, validate(e, out.orders).codes)


def test_label_episode_first_success():
    e = ep(unavailable=["A"])
    lr, rows = label_episode(e, 1.0)
    assert lr["label"] == "R2"
    assert [r["tool"] for r in rows] == ["R1", "R2", "R3"]
    lr, rows = label_episode(ep(), 1.0)
    assert lr["label"] == "no_action" and rows == []


def test_label_r3_when_plan_stocks_cannot_absorb():
    # 3 of 5 plan stocks unavailable: 2 x 35% = 70% < 90% -> needs other universe stocks
    lr, rows = label_episode(ep(unavailable=["A", "B", "C"]), 1.0)
    assert lr["label"] == "R3"
    assert rows[1]["failure_reason"] == "UNDER_INVESTED"


def test_label_no_success_is_proven_not_timeout():
    lr, rows = label_episode(ep(unavailable=U), 1.0)
    assert lr["label"] == "no_success" and not lr["any_timeout"]
    assert rows[2]["failure_reason"] == "INFEASIBLE"
