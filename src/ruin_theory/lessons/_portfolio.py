"""One exponential portfolio for F06–F08, in years and thousands of euros.

Lefèvre pp. 1–3, 29–31. Asmussen & Albrecher (2010), I.1, IV.1, V.1
and XV.1a. Models, simulation and quadrature come from the package.
All histories reach the deadline. Continue after a crossing only to study
the mathematics of the unstopped process.
"""

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

import numpy as np

from ruin_theory import (
    CramerLundbergProcess,
    SimulationPath,
    exponential,
    finite_time_ruin_exponential,
    safety_loading,
    simulate_path,
)

YEARS = 10
EXAMPLE = 129  # Chosen to show a crossing and a subsequent recovery.
SEED = 108  # Separate stream for the large sample.
N = 2000
RESERVES = (3, 5)


def integer(value, name, low=0, high=None):
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value < low
        or (high is not None and value > high)
    ):
        raise ValueError(f"Invalid {name}. Choose an integer in the lesson range.")
    return int(value)


def next_sample_seed(seed):
    """Keep the deliberately selected teaching history out of every redraw."""
    candidate = integer(seed, "seed") + 1
    return candidate + 1 if candidate == EXAMPLE else candidate


def portfolio(premium_eur=1250, capital=3):
    """The premium control is in whole euros per year. Model amounts are in €1,000."""
    rate = integer(premium_eur, "premium", 750, 1500)
    return CramerLundbergProcess(
        initial_capital=integer(capital, "capital", 0, 6),
        premium_rate=rate / 1000,
        claim_arrival_rate=1,
        claim_distribution=exponential(rate=1),
    )


def margins(model):
    """Return annual reserve drift, relative loading and mean loss per claim.

    The third quantity is the expectation at an unrestricted step, not
    conditional on an observed number of payments by the deadline.
    """
    if (
        not isinstance(model, CramerLundbergProcess)
        or not 0 < model.claim_intensity < np.inf
        or not 0 <= model.premium_rate < np.inf
    ):
        raise ValueError(
            "A classical portfolio needs a finite nonnegative premium and a positive finite mean annual cost."
        )
    drift = model.premium_rate - model.claim_intensity
    return drift, safety_loading(model), -drift / model.claim_arrival_rate


def replay(premium_eur, seed=EXAMPLE):
    """Reusing the seed keeps payments fixed when changing the premium."""
    return simulate_path(
        portfolio(premium_eur), YEARS, seed=integer(seed, "seed"), stop_at_ruin=False
    )


@dataclass(frozen=True)
class Cohort:
    """Complete paired histories. Path i has identical payments for every capital."""

    paths: tuple[SimulationPath, ...]
    peak: np.ndarray
    final_loss: np.ndarray

    def events(self, capital):
        """Strict path and terminal tests on the same histories, in that order."""
        u = integer(capital, "capital", 0, 6)
        return self.peak > u, self.final_loss > u

    def table(self, capital):
        """Rows: ever negative, never negative. Columns: ends negative, otherwise."""
        a, b = self.events(capital)
        return np.bincount(2 * (~a).astype(int) + (~b), minlength=4).reshape(2, 2)


def cohort(seed, n):
    """Simulate n independent full ten-year records in O(n + total claims).

    Hold the records for the two paired tests and the F08 capital comparison.
    The minimum and the closing reserve each translate by the change in u.
    """
    size = integer(n, "sample size", 1, N)
    seed = integer(seed, "seed")
    return _sample(seed, size)


@lru_cache(maxsize=3)
def _sample(seed, n):
    model = portfolio()
    rng = np.random.default_rng(seed)
    paths = tuple(simulate_path(model, YEARS, seed=rng, stop_at_ruin=False) for _ in range(n))
    peak = np.array([p.initial_capital - p.minimum_reserve for p in paths])
    final_loss = np.array([p.initial_capital - p.terminal_reserve for p in paths])
    for values in (peak, final_loss):
        values.setflags(write=False)
    return Cohort(paths, peak, final_loss)


def benchmark(capital):
    """A&A V.1, Proposition 1.3, (1.6), after setting t' = 1.25t."""
    u = integer(capital, "capital", 0, 6)
    return finite_time_ruin_exponential(portfolio(capital=u), u, YEARS, epsabs=1e-11)
