"""F09. Fixed-n confidence limits and the original F08 samples."""

from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.stats import beta, binom, norm

import ruin_theory as rt
from ruin_theory.lessons._intervals import SIZES, batches, checkpoints, intervals
from ruin_theory.lessons._portfolio import N, SEED, benchmark, portfolio
from ruin_theory.lessons._review_plots import limits, repetitions


@pytest.mark.parametrize("n", [1, 2, 10, 20, 100, 2000])
def test_score_equation_and_exact_beta_tails(n):
    z = norm.ppf(0.975)
    for k in {0, 1, n // 2, n - 1, n}:
        r = intervals([10.0] * k + [np.inf] * (n - k))
        assert r.failures == k and r.size == n
        for q in r.wilson:
            assert 0 <= q <= 1
            assert n * (k / n - q) ** 2 == pytest.approx(z * z * q * (1 - q), abs=1e-14)
        expected = (
            beta.ppf(0.025, k, n - k + 1) if k else 0.0,
            beta.isf(0.025, k + 1, n - k) if k < n else 1.0,
        )
        np.testing.assert_allclose(r.exact, expected, rtol=0, atol=2e-12)


def test_same_interval_as_direct_estimator_for_same_observations():
    est = rt.estimate_ruin_probability(portfolio(), 10, n_simulations=N, seed=SEED)
    same = intervals(est.ruin_times)
    assert same.wilson == (est.ci_low, est.ci_high)
    assert same.fraction == est.probability
    assert same.failures == 559
    # F08 uses full trajectories throughout, drawing different paths after early stops.
    assert [r.failures for r in checkpoints()] == [0, 1, 13, 24, 59, 127, 283, 588]


def test_zero_failures_and_exact_coverage():
    for n, r in zip(SIZES, checkpoints(True)):
        assert r.fraction == r.wilson[0] == r.exact[0] == 0
        assert r.exact[1] == pytest.approx(-np.expm1(np.log(0.025) / n), abs=1e-12)
    p = benchmark(3)
    assert checkpoints()[0].wilson[1] < p < checkpoints()[0].exact[1]
    bounds = [intervals([10.0] * k + [np.inf] * (10 - k)) for k in range(11)]
    for q in [0.0, 1e-6, 0.05, p, 0.5, 0.95, 1.0]:
        masses = binom.pmf(range(11), 10, q)
        inside = [r.exact[0] <= q <= r.exact[1] for r in bounds]
        assert sum(masses[inside]) >= 0.95 - 1e-12


@pytest.mark.parametrize("compact", [True, False])
def test_twenty_disjoint_batches_and_charts(compact):
    p = benchmark(3)
    for seed, misses in [(108, []), (109, [8])]:
        rows = batches(seed)
        assert len(rows) == 20
        assert sum(b.size for b in rows) == N
        assert sum(b.failures for b in rows) == (588 if seed == 108 else 595)
        assert [i for i, b in enumerate(rows, 1) if not b.wilson[0] <= p <= b.wilson[1]] == misses
        graph = ElementTree.fromstring(repetitions(rows, 0, p, compact=compact))
        assert len(graph.findall(".//*[@class='miss']")) == len(misses)
    for zero in (False, True):
        for r in checkpoints(zero):
            graph = ElementTree.fromstring(limits(r, None if zero else p, compact=compact))
            assert len(graph.findall(".//*[@class='expect']")) == int(not zero)
            assert len(graph.findall(".//*[@class='balance']")) == 2


@pytest.mark.parametrize("bad", [[], [0.0], [-1.0], [np.nan], [-np.inf], [10.01], [[4.0, 5.0]]])
def test_invalid_histories(bad):
    with pytest.raises(ValueError):
        intervals(bad)
