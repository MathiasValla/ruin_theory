"""F04. A compound Poisson portfolio on a €500 grid.

Lefèvre, pp. 29 and 35–38. Asmussen & Albrecher (2010), XVI.2c,
Proposition 2.4 and Remark 2.5. Counts are independent of iid payments.
The two payment amounts, equal probabilities and periods are teaching choices.
"""

from dataclasses import dataclass
from math import exp, factorial
from numbers import Integral

import numpy as np

from ruin_theory import compound_poisson_distribution

STEP = 500
LIMIT = 9  # individual lattice indices 0 to 9, then one strict upper tail
SEVERITY = (0.0, 0.5, 0.0, 0.5)
RATE = 2
PERIODS = (6, 12, 18, 24)
SIZE = 10_000
INITIAL_SEED = 104


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def mean_count(months):
    """Expected count in the complete observation period, including its endpoint."""
    if _integer(months, "months") not in PERIODS:
        raise ValueError("Choose 6, 12, 18 or 24 months")
    return RATE * months / 12


def conditional(count):
    """Return all masses of S/500 given N=count, including unattainable indices.

    The empty sum has mass one at zero. Each convolution adds one payment.
    Only counts through LIMIT can contribute to the individual displayed totals.
    """
    count = _integer(count, "count")
    if count > LIMIT:
        raise ValueError(f"The classroom table uses counts through {LIMIT}")
    masses = np.array([1.0])
    for _ in range(count):
        masses = np.convolve(masses, SEVERITY)
    return masses


def panjer(months):
    """Return exact lattice masses and one final bucket containing P(S > €4,500).

    Pass the period mean to the package. max_aggregate counts grid steps.
    For these horizons the remaining tail is at least 0.0068, safely above
    the package's roundoff tolerance. Do not normalize the finite table.
    """
    law = compound_poisson_distribution(
        SEVERITY, mean=mean_count(months), grid_step=STEP, max_aggregate=LIMIT
    )
    return np.r_[law.pmf, law.survival(STEP * LIMIT)]


def contributions(units):
    """For each feasible n return n, P(N=n), P(S=500j | N=n) and their product.

    The mixture view always covers one year. Because each claim costs at least
    one unit, the sum for an individual index j ends at n=j.
    """
    units = _integer(units, "units")
    if units > LIMIT:
        raise ValueError("A pooled tail is not an individual amount")
    rows = []
    for n in range(units + 1):
        pmf = conditional(n)
        if units < len(pmf) and pmf[units] > 0:
            weight = exp(-RATE) * RATE**n / factorial(n)
            rows.append((n, weight, pmf[units], weight * pmf[units]))
    return rows


def layers():
    """Split the annual law into contributions from 0, 1, 2, 3 and 4+ claims.

    No count below four can reach the pooled tail. Use the Panjer tail for that last
    bucket, including all counts above the displayed grid.
    """
    pieces = np.zeros((5, LIMIT + 2))
    for j in range(LIMIT + 1):
        for n, _, _, joint in contributions(j):
            pieces[min(n, 4), j] += joint
    pieces[-1, -1] = panjer(12)[-1]
    return pieces


@dataclass(frozen=True)
class Sample:
    months: int
    seed: int
    count: np.ndarray
    large: np.ndarray

    @property
    def totals(self):
        return STEP * (self.count + 2 * self.large)

    def histogram(self):
        bins = np.minimum(self.totals // STEP, LIMIT + 1)
        return np.bincount(bins, minlength=LIMIT + 2)


def simulate(months, seed):
    """Draw independent periods in O(SIZE) space and expected time.

    Given n claims, the number paying €1,500 is Binomial(n, 1/2).
    Draw the whole aggregate, including any amount beyond the graph's grid.
    """
    seed = _integer(seed, "seed")
    rng = np.random.default_rng(seed)
    count = rng.poisson(mean_count(months), SIZE)
    return Sample(months, seed, count, rng.binomial(count, 0.5))
