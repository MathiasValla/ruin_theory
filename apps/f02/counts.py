"""F02. Homogeneous Poisson arrivals. Dates are in years, with year j = (j-1, j].

The model follows Lefèvre's course p. 1 and Asmussen & Albrecher (2010), I.3.
One record uses the package clock. The separate repeated-years experiment
samples the exact annual count law and keeps the upper tail in the last bin.
"""

from dataclasses import dataclass
from math import exp, expm1, isfinite
from numbers import Integral, Real

import numpy as np
from scipy.stats import poisson

from ruin_theory import CramerLundbergProcess, deterministic, simulate_path

DEFAULT_RATE = 2.0
INITIAL_SEED = 113
YEARS = 5
REPEATS = 10_000
TAIL = 8


@dataclass(frozen=True)
class Experiment:
    rate: float
    seed: int
    times: np.ndarray
    counts: np.ndarray
    repeated: np.ndarray

    @property
    def gaps(self):
        return np.diff(self.times, prepend=0.0)

    @property
    def p_zero(self):
        return exp(-self.rate)

    def histogram(self):
        """Counts and model probabilities for 0, ..., TAIL-1, TAIL or more."""
        observed = np.bincount(np.minimum(self.repeated, TAIL), minlength=TAIL + 1)
        law = poisson(self.rate)
        expected = np.r_[law.pmf(np.arange(TAIL)), law.sf(TAIL - 1)]
        return observed, expected


def annual_counts(times):
    """Difference the right-continuous count at successive year ends."""
    cumulative = np.searchsorted(times, np.arange(1, YEARS + 1), side="right")
    return np.diff(cumulative, prepend=0)


def experiment(rate: float, seed: int) -> Experiment:
    """Replay the same exponential draws when the rate changes at fixed seed.

    The constant unit claim uses no random numbers. Continue through every
    event since an account balance should never truncate this counting process.
    """
    if (
        isinstance(rate, bool)
        or not isinstance(rate, Real)
        or not isfinite(rate)
        or not 0.5 <= rate <= 5
    ):
        raise ValueError("Choose an annual claim rate from 0.5 to 5.")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("Use a nonnegative integer seed.")
    model = CramerLundbergProcess(claim_arrival_rate=rate, claim_distribution=deterministic(1))
    path = simulate_path(model, YEARS, seed=int(seed), stop_at_ruin=False)
    times = path.claim_times
    repeated = np.random.default_rng([int(seed), 1]).poisson(rate, size=REPEATS)
    return Experiment(rate, int(seed), times, annual_counts(times), repeated)


def choices(rate: float) -> dict[str, str]:
    """Label candidate answers for a full year, retaining unrounded probabilities."""
    values = {"never": 0.0, "none": exp(-rate), "one_plus": -expm1(-rate), "ratio": 1 / (1 + rate)}
    return {key: f"{prob:.1%}" for key, prob in sorted(values.items(), key=lambda item: item[1])}
