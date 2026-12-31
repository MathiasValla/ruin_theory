"""F07. Distinguish the event at maturity from the minimum before maturity."""

from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.stats import gamma, poisson

import ruin_theory as rt
from ruin_theory.lessons._portfolio import EXAMPLE, N, SEED, Cohort, cohort, portfolio
from ruin_theory.lessons._portfolio_plots import scatter, trajectory


def test_stopping_loses_the_recovery():
    p = cohort(EXAMPLE, 20).paths[0]
    stopped = rt.simulate_path(portfolio(), 10, seed=EXAMPLE, stop_at_ruin=True)
    assert p.ruin_time == stopped.ruin_time == pytest.approx(2.7266154413)
    assert p.minimum_reserve < stopped.terminal_reserve < 0
    assert p.terminal_reserve == pytest.approx(1.93218, abs=5e-6)
    assert "€1,932.18" in trajectory(p, closing=True)


@pytest.mark.parametrize("u", range(7))
def test_matched_events_from_payments_alone(u):
    sample = cohort(SEED, N)
    a, b = sample.events(u)
    assert not np.any(~a & b)
    for i, p in enumerate(sample.paths):
        losses = np.cumsum(p.claim_sizes) - 1.25 * p.claim_times
        assert a[i] == np.any(losses > u)
        assert b[i] == (p.claim_sizes.sum() > u + 12.5)
    assert sample.table(u).sum() == N
    assert sample.table(u)[0, 1] == a.sum() - b.sum()
    # F04 conditioning argument. The omitted Poisson mass bounds the truncation.
    j = np.arange(1, 100)
    prob = poisson.pmf(j, 10) @ gamma.sf(u + 12.5, a=j)
    assert poisson.sf(99, 10) < 1e-60
    assert abs(b.mean() - prob) < 5 * np.sqrt(prob * (1 - prob) / N)


def test_equality_and_strict_inequality_at_either_threshold():
    above = np.nextafter(3.0, np.inf)
    s = Cohort((), np.array([3.0, above, above]), np.array([3.0, 3.0, above]))
    np.testing.assert_array_equal(s.table(3), [[1, 1], [0, 1]])


@pytest.mark.parametrize(
    "seed,n,u,expected",
    [
        (EXAMPLE, 20, 3, [[3, 4], [0, 13]]),
        (EXAMPLE, 20, 5, [[2, 3], [0, 15]]),
        (SEED, N, 3, [[247, 341], [0, 1412]]),
        (SEED, N, 5, [[130, 148], [0, 1722]]),
    ],
)
def test_visible_counts_and_dots(seed, n, u, expected):
    s = cohort(seed, n)
    np.testing.assert_array_equal(s.table(u), expected)
    for compact in (True, False):
        graph = ElementTree.fromstring(scatter(s, u, compact=compact))
        for name, count in zip(["negative", "recovered", "safe"], [*expected[0], expected[1][1]]):
            dots = graph.find(f".//*[@class='dots {name}']")
            assert dots.get("d").count("M") == count
    with pytest.raises(ValueError):
        s.peak[0] = 0


@pytest.mark.parametrize(
    "seed,n", [(-1, 20), (True, 20), (1, False), (1, 0), (1, N + 1), (1, 20.5)]
)
def test_invalid_draws(seed, n):
    with pytest.raises(ValueError):
        cohort(seed, n)
