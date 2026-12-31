"""F08. Compare integration with a separate queue calculation and paired draws."""

from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.special import gammaincc
from scipy.stats import poisson

import ruin_theory as rt
from ruin_theory.lessons._portfolio import (
    EXAMPLE,
    N,
    SEED,
    benchmark,
    cohort,
    next_sample_seed,
    portfolio,
)
from ruin_theory.lessons._portfolio_plots import trajectory


def queue_mixture(u):
    """Asmussen & Albrecher (2010), V.1, p. 119, proof leading to (1.7).

    Uniformize the empty M/M/1 queue. The original clock gives 1 arrival
    and 1.25 potential departures per year. An idle departure leaves it
    empty. For q jobs, unfinished work in money units has law Gamma(q,1).
    Mix over the number of clock ticks, retaining 0 to 100 inclusive.
    """
    ticks = poisson.pmf(np.arange(101), 22.5)
    assert poisson.sf(100, 22.5) < 1e-25
    state = np.array([1.0])
    tail = gammaincc(np.arange(1, 101), u)
    answer = 0.0
    for k, weight in enumerate(ticks):
        answer += weight * (state[1:] @ tail[:k])
        updated = np.zeros(k + 2)
        updated[1:] += state / 2.25
        updated[:-2] += state[1:] * (1.25 / 2.25)
        updated[0] += state[0] * (1.25 / 2.25)
        state = updated
    return answer


@pytest.mark.parametrize("u", range(7))
def test_numerical_benchmark_and_sampling_tolerance(u):
    expected = queue_mixture(u)
    assert abs(benchmark(u) - expected) < 1e-11
    sample = cohort(SEED, N)
    failed, _ = sample.events(u)
    assert abs(failed.mean() - expected) < 5 * np.sqrt(expected * (1 - expected) / N)
    assert rt.finite_time_ruin_exponential(portfolio(), u, 0) == 0
    assert benchmark(u) < rt.finite_time_ruin_exponential(portfolio(), u, 15)


def test_same_claim_histories_even_after_the_lower_reserve_fails():
    sample = cohort(SEED, N)
    low, high = (sample.events(u)[0] for u in (3, 5))
    np.testing.assert_array_equal(low, [p.ruined for p in sample.paths])
    rng = np.random.default_rng(SEED)
    for i, p in enumerate(sample.paths):
        richer = rt.simulate_path(portfolio(capital=5), 10, seed=rng, stop_at_ruin=False)
        np.testing.assert_array_equal(p.claim_times, richer.claim_times)
        np.testing.assert_array_equal(p.claim_sizes, richer.claim_sizes)
        assert richer.ruined == high[i]
    assert not np.any(~low & high)
    assert np.count_nonzero(low & ~high) == 310
    np.testing.assert_array_equal(low & ~high, (sample.peak > 3) & (sample.peak <= 5))


def test_prediction_plot_and_separate_streams():
    example = cohort(EXAMPLE, 20).paths[0]
    graph = ElementTree.fromstring(trajectory(example, extra=2))
    assert "€2,000" in graph.get("aria-label")
    assert len(graph.findall(".//{*}polyline")) == 2
    seed = SEED
    for _ in range(50):
        assert seed != EXAMPLE
        seed = next_sample_seed(seed)
    assert seed == SEED + 51


@pytest.mark.parametrize("bad", [True, -1, 7, np.nan, 3.25])
def test_bad_capital(bad):
    with pytest.raises(ValueError, match="capital"):
        benchmark(bad)
