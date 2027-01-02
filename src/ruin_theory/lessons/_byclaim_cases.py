"""Deterministic I grids. See _byclaim_text.READING for model sources."""

from functools import lru_cache
import math

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

import ruin_theory as rt
from ._byclaim_text import VIEWS
from ._comparisons import Grid
from ._portfolio import integer

CASES = {k: c for views in VIEWS.values() for k, c in views.items()}
SERIES = {
    "batch": ("Probability of a paid follow-up", "Probability", ("Poisson", "Geometric"), "prob"),
    "lag": (
        "Expected loss per period",
        "€1,000",
        ("Paid in period 1", "Paid in period 2", "Outstanding at 1"),
        "money",
    ),
    "memory": (
        "Expected by-claim counts",
        "Files",
        ("Period 1", "Period 10", "Stationary"),
        "count",
    ),
    "spend": (
        "Expected net income",
        "€1,000 per period",
        ("Period 1", "Period 10", "Long run"),
        "money",
    ),
    "coupling": (
        "Cross-line count covariance",
        "Covariance",
        ("Period 1", "Stationary"),
        "count",
    ),
}


def _value(key, value):
    _, lo, hi, step, _ = CASES[key].slider
    v = integer(value, key, lo, hi)
    if (v - lo) % step:
        raise ValueError("Choose a value on the slider grid.")
    return v


def batch(mean, law="poisson"):
    return rt.ByClaimModel(0.6, rt.exponential(2), count_mean=mean, count_distribution=law)


def scalar(alpha, spend=0):
    """Eq. (16) with initial capital 10 and exponential rates 0.5 and 1."""
    return rt.INARByClaimModel(
        10, 37 - spend, 10, 10, alpha, rt.exponential(0.5), rt.exponential(1)
    )


def target(key, value):
    v = _value(key, value)
    if key == "batch":
        silent = 0.6 * batch(v / 10).count_pgf(0)
        return silent / (0.4 + silent)
    if key == "lag":
        return 4 * 2 * (v / 100) * batch(1.5).expected_amount_per_primary()
    raise ValueError("Only I01 has numerical targets.")


def joint_moments(cross):
    """Conditional covariance recursion for independent Bernoulli draws per edge.

    Start with independent Poisson ancestors at the stationary means. Work
    and storage are constant on the fixed 2-line, 10-period design.
    """
    if not math.isfinite(cross) or not 0 <= cross <= 1:
        raise ValueError("Cross-line probability must lie in [0, 1].")
    a = np.array([[0.41, cross], [0.05, 0.30]])
    # The spectral radius is below one on this whole interval.
    rates = np.array([5, 7])
    mean = np.linalg.solve(np.eye(2) - a, rates)
    noise = np.diag(rates + (a * (1 - a)) @ mean)
    first = a @ np.diag(mean) @ a.T + noise
    tenth = first
    for _ in range(9):
        tenth = a @ tenth @ a.T + noise
    limit = solve_discrete_lyapunov(a, noise)
    return mean, first, tenth, limit


def row(key, value):
    v = _value(key, value)
    if key == "batch":
        return tuple(
            0.6 * (1 - batch(v / 10, law).count_pgf(0)) for law in ("poisson", "geometric")
        )
    if key == "lag":
        cost = 4 * batch(1.5).expected_amount_per_primary()
        due = cost * v / 100
        return 8 + cost - due, 8 + cost, due
    if key == "coupling":
        _, first, _, limit = joint_moments(v / 100)
        return first[0, 1], limit[0, 1]
    p = v / 1000 if key == "spend" else 0
    alpha = 0.55 * math.exp(-0.45 * p) if key == "spend" else v / 100
    counts = scalar(alpha, p).expected_byclaim_counts(10)
    means = np.array([counts[0], counts[-1], 10 / (1 - alpha)])
    return means if key == "memory" else 37 - p - 20 - means


@lru_cache(maxsize=5)
def grid(key):
    axis, start, stop, step, _ = CASES[key].slider
    x = np.arange(start, stop + 1, step)
    title, y, labels, unit = SERIES[key]
    return Grid(title, axis, y, x, labels, np.array([row(key, v) for v in x]).T, unit)


@lru_cache(maxsize=1)
def benchmark():
    """Independent Table 1 estimate. Strict ruin at reviews 1 through 10."""
    result = rt.estimate_inar_byclaim_ruin_probability(
        scalar(0.1), 10, seed=2206, n_simulations=200_000, ci_level=0.99, ruin_inclusive=False
    )
    return result.probability, result.ci_low, result.ci_high, np.mean(result.ruin_times == 10)
