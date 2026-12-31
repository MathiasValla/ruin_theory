"""F05. Observe the loss process at each claim on a complete classical path.

Lefèvre, handwritten course p. 2, and Asmussen & Albrecher (2010), IV.1,
p. 73. The walk is indexed by the number of claims, starting at zero.
All times are in years and money is in euros. No Shiny dependency.
"""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import numpy as np

from ruin_theory import CramerLundbergProcess, SimulationPath, empirical, simulate_path
from ruin_theory.lessons._history import DEFAULT, HORIZON, RATE

INITIAL_SEED = 105


@dataclass(frozen=True)
class LossWalk:
    """One row per claim, with the opening value prepended only to levels."""

    path: SimulationPath
    waits: np.ndarray
    earned: np.ndarray
    increments: np.ndarray
    levels: np.ndarray

    @property
    def peak(self) -> float:
        """Smallest nonnegative capital covering this particular history."""
        return float(self.levels.max())

    @property
    def first(self) -> int | None:
        """One-based claim number of the first strictly negative reserve."""
        hits = np.flatnonzero(self.levels > self.path.initial_capital)
        return int(hits[0]) if hits.size else None

    @property
    def ruin_time(self) -> float | None:
        index = self.first
        return None if index is None else float(self.path.claim_times[index - 1])


def embed(path: SimulationPath) -> LossWalk:
    """Compute Y_n = sum_{i<=n}(X_i - c W_i) in O(n) time and space.

    Requires a full classical history on [0,T], including payments at T.
    Premium must be constant and nonnegative. Claim epochs are distinct.
    The path may continue hypothetically beyond ruin. The tail after the last
    payment earns premium but contributes no additional step. Use unrounded
    values throughout, in particular when comparing with capital.
    """
    t = np.asarray(path.claim_times, dtype=float)
    x = np.asarray(path.claim_sizes, dtype=float)
    if (
        not all(isfinite(a) for a in (path.horizon, path.premium_rate, path.initial_capital))
        or path.horizon <= 0
        or path.initial_capital < 0
        or path.premium_rate < 0
        or not len(path.times)
        or path.times[-1] != path.horizon
        or len(path.injection_times)
        or len(path.injection_sizes)
    ):
        raise ValueError("Use a complete classical path with nonnegative capital and premium.")
    if (
        t.ndim != 1
        or t.shape != x.shape
        or not np.isfinite(t).all()
        or not np.isfinite(x).all()
        or (x < 0).any()
        or (t > path.horizon).any()
    ):
        raise ValueError("Match each date through the horizon to a nonnegative claim.")
    gaps = np.diff(t, prepend=0.0)
    if (gaps <= 0).any():
        raise ValueError("Claim dates must be positive and strictly increasing.")
    with np.errstate(over="raise", invalid="raise"):
        earned = path.premium_rate * gaps
        steps = x - earned
        levels = np.r_[0.0, np.cumsum(steps)]
    return LossWalk(path, gaps, earned, steps, levels)


def draw_path(seed: int = INITIAL_SEED, capital: int = DEFAULT) -> SimulationPath:
    """Simulate a five-year history with rate one and F04's two payment amounts.

    The equal masses are specified exactly by empirical([500, 1500]).
    Reusing the seed holds the entire claim record fixed as capital moves.
    """
    for value in (seed, capital):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError("Use a nonnegative integer for the seed and opening capital.")
    model = CramerLundbergProcess(
        initial_capital=capital,
        premium_rate=RATE,
        claim_arrival_rate=1,
        claim_distribution=empirical([500, 1500]),
    )
    return simulate_path(model, HORIZON, seed=seed, stop_at_ruin=False)
