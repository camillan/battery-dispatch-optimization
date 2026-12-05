"""Tests for src/optimizer.py, using made-up days where we know the right answer.

Battery for all tests: 1 MW, 4 MWh, 85% round-trip efficiency (from config).
Tests about the battery's physics turn wear off (NO_WEAR) so their hand-worked
answers stay simple; the wear tests at the bottom turn it on.
"""

import numpy as np
import pytest

from src.optimizer import optimize_day, profit, revenue, wear

NO_WEAR = {"wear_cost": 0.0}


def day(default: float, overrides: dict[int, float], hours: int = 24) -> np.ndarray:
    """24 hourly prices, all `default` except the hours given in `overrides`."""
    p = np.full(hours, default, dtype=float)
    for h, price in overrides.items():
        p[h] = price
    return p


def check_physical_rules(plan, energy_mwh=4.0, power_mw=1.0):
    """Rules every plan must follow, whatever the prices."""
    both = (plan["charge_mw"] > 1e-6) & (plan["discharge_mw"] > 1e-6)
    assert not both.any(), "charged and discharged in the same hour"
    assert (plan["charge_mw"] <= power_mw + 1e-6).all()
    assert (plan["discharge_mw"] <= power_mw + 1e-6).all()
    assert (plan["soc_mwh"] >= -1e-6).all() and (plan["soc_mwh"] <= energy_mwh + 1e-6).all()
    assert plan["soc_mwh"].iloc[-1] == pytest.approx(0, abs=1e-6), "didn't end the day empty"


def test_flat_prices_do_nothing():
    prices = day(30, {})
    plan = optimize_day(prices, **NO_WEAR)
    assert (plan["net_mw"].abs() < 1e-6).all()
    assert revenue(plan, prices) == pytest.approx(0, abs=1e-6)


def test_worked_example_earns_164():
    # Cheap ($10) hours 0-3, expensive ($60) hours 18-21, $55 otherwise.
    # Best plan: buy 4 MWh at $10 (= $40), sell the 3.4 MWh that survives
    # the 85% round trip at $60 (= $204). Profit $164.
    # ($55 is too pricey to buy extra: only 85% comes back, worth $51.)
    prices = day(55, {0: 10, 1: 10, 2: 10, 3: 10, 18: 60, 19: 60, 20: 60, 21: 60})
    plan = optimize_day(prices, **NO_WEAR)
    check_physical_rules(plan)
    assert revenue(plan, prices) == pytest.approx(164, abs=1e-3)
    assert plan.loc[0:3, "charge_mw"].sum() == pytest.approx(4, abs=1e-4)
    assert plan.loc[18:21, "discharge_mw"].sum() == pytest.approx(3.4, abs=1e-4)


def test_small_spread_not_worth_the_losses():
    # $50 vs $55: buying at 50 and getting back 85% at 55 ($46.75) loses money.
    prices = day(55, {h: 50 for h in range(12)})
    plan = optimize_day(prices, **NO_WEAR)
    assert (plan["net_mw"].abs() < 1e-6).all()


def test_charges_when_prices_are_negative():
    prices = day(40, {10: -20, 11: -20, 12: -20, 13: -20})
    plan = optimize_day(prices, **NO_WEAR)
    check_physical_rules(plan)
    assert plan.loc[10:13, "charge_mw"].sum() > 3.9  # gets paid to charge
    assert revenue(plan, prices) > 0


def test_never_charges_and_discharges_together_on_all_negative_day():
    # A plain LP would "cheat" here, charging and discharging at once to
    # waste energy and get paid. The yes/no switch must prevent that.
    plan = optimize_day(day(-50, {}), **NO_WEAR)
    check_physical_rules(plan)


def test_rules_hold_on_random_days():
    rng = np.random.default_rng(0)
    for _ in range(20):
        prices = rng.normal(30, 30, 24)
        check_physical_rules(optimize_day(prices, **NO_WEAR))


@pytest.mark.parametrize("hours", [23, 25])
def test_daylight_saving_days(hours):
    prices = np.linspace(-10, 60, hours)
    plan = optimize_day(prices, **NO_WEAR)
    assert len(plan) == hours
    check_physical_rules(plan)


def test_revenue_uses_actual_prices_not_forecast():
    # Plan made from a forecast that expects a $60 evening...
    forecast = day(55, {0: 10, 1: 10, 2: 10, 3: 10, 18: 60, 19: 60, 20: 60, 21: 60})
    plan = optimize_day(forecast, **NO_WEAR)
    # ...but the evening actually comes in at $20. Same plan, paid at actual.
    actual = forecast.copy()
    actual[18:22] = 20
    assert revenue(plan, actual) == pytest.approx(3.4 * 20 - 4 * 10, abs=1e-3)  # $28


# --- Wear cost --------------------------------------------------------------

def test_spread_that_pays_losses_but_not_wear_is_skipped():
    # Buy at $30, sell at $50: per MWh delivered, 50 - 30/0.85 = $14.71.
    # That beats the round-trip loss, but not $20 of wear.
    prices = day(30, {h: 50 for h in range(18, 22)})
    assert optimize_day(prices, **NO_WEAR)["discharge_mw"].sum() > 3  # trades without wear
    plan = optimize_day(prices, wear_cost=20.0)
    assert (plan["net_mw"].abs() < 1e-6).all()


def test_wide_spread_still_trades_with_wear():
    # Worked example: buy 4 MWh at $10, sell 3.4 MWh at $60.
    # Revenue $164, wear 3.4 x $20 = $68, profit $96.
    prices = day(55, {0: 10, 1: 10, 2: 10, 3: 10, 18: 60, 19: 60, 20: 60, 21: 60})
    plan = optimize_day(prices, wear_cost=20.0)
    check_physical_rules(plan)
    assert revenue(plan, prices) == pytest.approx(164, abs=1e-3)
    assert wear(plan, 20.0) == pytest.approx(68, abs=1e-3)
    assert profit(plan, prices, 20.0) == pytest.approx(96, abs=1e-3)


def test_wear_never_increases_cycling():
    rng = np.random.default_rng(1)
    for _ in range(10):
        prices = rng.normal(30, 30, 24)
        free = optimize_day(prices, **NO_WEAR)["discharge_mw"].sum()
        worn = optimize_day(prices, wear_cost=20.0)
        check_physical_rules(worn)
        assert worn["discharge_mw"].sum() <= free + 1e-6
