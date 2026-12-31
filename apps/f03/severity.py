"""One claim in euros. Lefèvre pp. 1, 18, 20–21 and Asmussen & Albrecher I.2.

Match the means of (2.1) and a rescaled (2.9). For the type I Pareto,
integrating alpha * scale**alpha * x**(r-alpha-1) from scale to infinity
gives a finite r-th moment exactly when r < alpha. Use raw_moment to
distinguish a divergent integral from a missing variance in the wrapper.
"""

from dataclasses import dataclass
from math import isfinite, log1p
from numbers import Integral, Real

import numpy as np

from ruin_theory import ClaimDistribution, empirical_moment, exponential, pareto, raw_moment

MEAN = 1_000
SHAPE = 1.5
SCALE = MEAN * (SHAPE - 1) / SHAPE
LAWS = (exponential(rate=1 / MEAN), pareto(shape=SHAPE, scale=SCALE))
NAMES = ("Exponential", "Pareto I")
SIZE = 10_000
INITIAL_SEED = 103
DEFAULT_THRESHOLD = 2_000
DEFAULT_PERCENTILE = 95


def quantiles(p: float) -> tuple[float, float]:
    """Invert the two survival functions at 1-p, with 0 < p < 1."""
    if isinstance(p, bool) or not isinstance(p, Real) or not 0 < p < 1:
        raise ValueError("Choose a probability strictly between 0 and 1.")
    return -MEAN * log1p(-p), SCALE * (1 - p) ** (-1 / SHAPE)


def probability_above(threshold: float) -> tuple[float, float]:
    """Strict exceedance of a nonnegative euro threshold for each claim law."""
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not isfinite(threshold)
        or threshold < 0
    ):
        raise ValueError("Choose a finite, nonnegative threshold in euros.")
    return tuple(float(law.survival(threshold)) for law in LAWS)


@dataclass(frozen=True)
class Sample:
    law: ClaimDistribution
    values: np.ndarray

    def above(self, threshold):
        return int(np.count_nonzero(self.values > threshold))

    def percentile(self, level):
        """Left inverse of the empirical CDF, rank ceil(n * level / 100)."""
        return float(np.quantile(self.values, level / 100, method="inverted_cdf"))

    def moment(self, order):
        return raw_moment(self.law, order), empirical_moment(self.values, order)


def experiment(seed: int) -> tuple[Sample, Sample]:
    """Draw two independent samples once per seed. Moving a marker reuses them."""
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("Use a nonnegative integer seed.")
    return tuple(
        Sample(law, law.sample(SIZE, rng=np.random.default_rng([int(seed), i])))
        for i, law in enumerate(LAWS)
    )
