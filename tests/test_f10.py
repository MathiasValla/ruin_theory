"""F10. Same cash flows, nested observations, inclusive deadline."""

from dataclasses import replace
from xml.etree import ElementTree

import numpy as np
import pytest

import ruin_theory as rt
from ruin_theory.lessons._history import reserve_path
from ruin_theory.lessons._inspections import inspect_path
from ruin_theory.lessons._portfolio import N, SEED, cohort, portfolio, replay
from ruin_theory.lessons._review_plots import inspection_chart


def test_teaching_ledger_and_first_recovery():
    p = replay(1250)
    annual, monthly, exact = (inspect_path(p, f) for f in (1, 12, 0))
    assert annual.first is None
    assert monthly.first == 2.75
    assert exact.first == p.ruin_time == pytest.approx(2.7266154413)
    assert exact.minimum == p.minimum_reserve
    assert annual.minimum == pytest.approx(0.0753848738795676)
    assert monthly.minimum == pytest.approx(-0.5961601906632)
    assert np.count_nonzero(monthly.balances < 0) == 9
    assert monthly.balances[37:49].min() > 0
    assert p.reserves[8] < 0
    np.testing.assert_array_equal(monthly.dates[::12], annual.dates)
    np.testing.assert_array_equal(monthly.balances[::12], annual.balances)
    for obs in (annual, monthly, exact):
        assert obs.dates[0] == 0 and obs.dates[-1] == 10
        assert obs.balances[-1] == p.terminal_reserve


def test_nested_monotonicity_against_payment_sum_and_f08():
    counts = np.zeros(5, dtype=int)
    for path in cohort(SEED, N).paths:
        annual, monthly, exact = (inspect_path(path, f) for f in (1, 12, 0))
        assert (exact.first or np.inf) <= (monthly.first or np.inf) <= (annual.first or np.inf)
        assert exact.minimum <= monthly.minimum <= annual.minimum
        assert exact.first == path.ruin_time
        j = np.searchsorted(path.claim_times, monthly.dates, side="right")
        test = 3 + 1.25 * monthly.dates - np.r_[0.0, np.cumsum(path.claim_sizes)][j]
        np.testing.assert_allclose(monthly.balances, test, atol=1e-12)
        counts += [
            annual.first is not None,
            inspect_path(path, 2).first is not None,
            inspect_path(path, 4).first is not None,
            monthly.first is not None,
            path.ruined,
        ]
    np.testing.assert_array_equal(counts, [491, 536, 563, 581, 588])


@pytest.mark.parametrize("f", [0, 1, 2, 4, 12])
def test_payment_at_deadline_touch_and_strict_crossing(f):
    for amount in (2.0, np.nextafter(2.0, np.inf)):
        hit = 1.0 if amount > 2 else None
        p = rt.SimulationPath(
            times=np.array([0.0, 1.0, 1.0]),
            reserves=np.array([1.0, 2.0, 2.0 - amount]),
            claim_times=np.array([1.0]),
            claim_sizes=np.array([amount]),
            ruin_time=hit,
            horizon=1.0,
            initial_capital=1.0,
            premium_rate=1.0,
        )
        obs = inspect_path(p, f)
        assert obs.first == hit and obs.balances[-1] == 2.0 - amount
        assert np.count_nonzero(obs.dates == 1) == 1
    assert inspect_path(reserve_path(2000), f).first == 2.0
    assert inspect_path(reserve_path(3000), f).first is None


def test_no_claims_or_early_stop():
    model = rt.CramerLundbergProcess(3, 1.25, 0.00001, rt.exponential(rate=1))
    path = rt.simulate_path(model, 10, seed=100)
    assert len(path.claim_sizes) == 0
    for f in (0, 1, 12):
        obs = inspect_path(path, f)
        np.testing.assert_allclose(obs.balances, 3 + 1.25 * obs.dates)
    with pytest.raises(ValueError):
        inspect_path(rt.simulate_path(portfolio(), 10, seed=129, stop_at_ruin=True), 1)
    with pytest.raises(ValueError):
        inspect_path(replace(path, horizon=10.5), 12)
    with pytest.raises(ValueError):
        inspect_path(replace(path, reserves=np.array([np.nan, 1.0])), 12)


@pytest.mark.parametrize("invalid", [-1, False, 0.5, 3, 13, "annual"])
def test_schedule(invalid):
    with pytest.raises(ValueError):
        inspect_path(replay(1250), invalid)


@pytest.mark.parametrize("compact", [True, False])
def test_inspection_dates_and_zoom(compact):
    p = replay(1250)
    for f, n in [(1, 0), (12, 9), (0, 3)]:
        obs = inspect_path(p, f)
        root = ElementTree.fromstring(inspection_chart(p, obs, 0, compact=compact))
        assert len(root.findall(".//*[@class='after']")) == n
        for year in range(1, 11):
            root = ElementTree.fromstring(inspection_chart(p, obs, year, compact=compact))
            if year == 4:
                assert "−€14.95" in "".join(root.itertext())
