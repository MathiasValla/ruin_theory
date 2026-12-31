"""F06. Translate the same ledger, including claims after the first crossing."""

from xml.etree import ElementTree

import numpy as np
import pytest

import ruin_theory as rt
from ruin_theory.lessons._portfolio import margins, portfolio, replay
from ruin_theory.lessons._portfolio_plots import cash, trajectory
from ruin_theory.lessons._walk import embed


@pytest.mark.parametrize("euros", range(750, 1501, 50))
def test_premium_only_changes_the_slope(euros):
    p, base = replay(euros), replay(1000)
    drift = (euros - 1000) / 1000
    assert margins(portfolio(euros)) == pytest.approx((drift, drift, -drift))
    np.testing.assert_array_equal(p.claim_times, base.claim_times)
    np.testing.assert_array_equal(p.claim_sizes, base.claim_sizes)
    np.testing.assert_allclose(p.reserves - base.reserves, p.times * drift, atol=1e-13)
    # Calculate from cumulative payments independently of the walk recursion.
    levels = np.cumsum(base.claim_sizes) - euros / 1000 * p.claim_times
    walk = embed(p)
    np.testing.assert_allclose(walk.levels[1:], levels, atol=1e-13)
    assert walk.ruin_time == p.ruin_time
    assert p.ruined == (euros < 1350)


def test_frequency_changes_yearly_but_not_per_claim_margin_at_fixed_loading():
    model = rt.CramerLundbergProcess(
        premium_rate=2.5, claim_arrival_rate=2, claim_distribution=rt.exponential(rate=1)
    )
    assert margins(model) == pytest.approx((0.5, 0.25, -0.25))
    with pytest.raises(ValueError):
        margins(None)


def test_first_deficit_is_not_the_binding_claim():
    p = replay(1250)
    rates = (np.cumsum(p.claim_sizes) - 3) / p.claim_times
    assert embed(p).first == 3
    assert np.argmax(rates) + 1 == 7
    assert rates.max() == pytest.approx(1.34856940)
    assert cash(-p.deficit_at_ruin) == "−€266.35"
    assert cash(p.minimum_reserve) == "−€606.99"
    assert cash(margins(portfolio())[0]) == "€250"
    assert not np.array_equal(replay(1250, 130).claim_sizes, p.claim_sizes)


@pytest.mark.parametrize("bad", [True, 1250.0, np.inf, "750", 749, 1501])
def test_bad_premium(bad):
    with pytest.raises(ValueError, match="premium"):
        replay(bad)


@pytest.mark.parametrize("compact", [False, True])
def test_claim_points_and_expected_lines(compact):
    p = replay(1250)
    for w, expected in [(None, (3, 5.5)), (embed(p), (0, -2))]:
        root = ElementTree.fromstring(trajectory(p, compact=compact, walk=w, mean=expected))
        line = root.find(".//*[@class='expect']")
        assert (float(line.get("y1")) < float(line.get("y2"))) == (w is not None)
        assert len(root.findall(".//*[@class='inspect']")) == 8
        assert len(root.findall(".//*[@class='halo']")) == 1
        assert "2.727" in root.get("aria-label")
