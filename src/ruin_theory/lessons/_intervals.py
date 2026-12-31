"""F09. Two fixed-sample intervals for the same ten-year event.

Asmussen & Albrecher (2010), XV.1a, pp. 461–462 gives the indicator.
Wilson (1927), pp. 209–210 and Clopper & Pearson (1934), pp. 406–407
supply the intervals. All observations are independent across histories.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.stats import binomtest

from ..results import _ruin_estimate_from_flags
from ._portfolio import N, SEED, YEARS, cohort, integer

SIZES = (10, 20, 50, 100, 250, 500, 1000, N)
BATCH_SIZE = 100
BATCHES = N // BATCH_SIZE


@dataclass(frozen=True)
class Intervals:
    failures: int
    size: int
    wilson: tuple[float, float]
    exact: tuple[float, float]

    @property
    def fraction(self):
        return self.failures / self.size


def intervals(times):
    """Use one first-passage time per full trajectory, +inf for survival.

    The same Wilson calculation as estimate_ruin_probability and the
    ordinary equal-tailed interval obtained with zero ambiguity allowance.
    O(n) to label histories, then two scalar binomial limits.
    """
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or not t.size or not np.all((t > 0) & ((t <= YEARS) | np.isposinf(t))):
        raise ValueError("Provide one first deficit time in (0, 10] or +inf per history.")
    flags = np.isfinite(t)
    k = int(flags.sum())
    est = _ruin_estimate_from_flags(flags, t, horizon=YEARS, ci_level=0.95, ci_method="wilson")
    # Return exact boundary values even if the score formula loses one ulp.
    score = (est.ci_low if k else 0.0, est.ci_high if k < t.size else 1.0)
    return Intervals(k, t.size, score, tuple(binomtest(k, t.size).proportion_ci(method="exact")))


def _times(seed):
    return np.array([p.ruin_time if p.ruined else np.inf for p in cohort(seed, N).paths])


@lru_cache(maxsize=2)
def checkpoints(zero=False):
    """Prefixes share histories. The all-survival scenario is hypothetical."""
    times = np.full(N, np.inf) if zero else _times(SEED)
    return tuple(intervals(times[:size]) for size in SIZES)


def batches(seed):
    """Disjoint batches within a run. Replaying a seed reuses the same batches."""
    return _batches(integer(seed, "seed"))


@lru_cache(maxsize=2)
def _batches(seed):
    return tuple(intervals(t) for t in _times(seed).reshape(BATCHES, BATCH_SIZE))
