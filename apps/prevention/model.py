"""Small independent teaching benchmark, in €1,000 and years.

Gauchon et al. (2020) (1)–(4), (10)–(11), (41)–(42), §3.
Gauchon et al. (2021) (1)–(3), (19)–(21), (33).
The two-pole inversion and finite-capital search are teaching calculations.
See P04 for the derivation. No package code is patched or imported here.
"""

from functools import lru_cache
import math
import numpy as np
from scipy.optimize import brentq, minimize_scalar

C = 1.25
LIMIT = 0.5
B = 1 / 3


def checked(x, lo, hi):
    val = np.asarray(x, float)
    if np.any(~np.isfinite(val)) or np.any((val < lo) | (val > hi)):
        raise ValueError(f"Expected a finite value between {lo} and {hi}.")
    return val


def one(p, threshold=0.0, a=2.0):
    """Fixed Exp(1) marks. Response is flat until the activation threshold."""
    p = checked(p, 0, 1.0)
    h = checked(threshold, 0, 0.4)
    freq = np.exp(-checked(a, 1.0, 2.0) * np.maximum(p - h, 0))
    return quantities(p, freq, freq, 1 - freq / (C - p))


def quantities(p, total, cost, k):
    d = C - p

    return dict(
        rate=total,
        cost=cost,
        net=d,
        drift=d - cost,
        rho=cost / d,
        loading=d / cost - 1,
        kappa=np.where(d > cost, k, np.nan),
    )


def threshold_choice(cap, h):
    """Compare zero, kink, stationary point and cap. Prefer the smaller tie."""
    cap = float(checked(cap, 0, 0.75))
    h = float(checked(h, 0, 0.4))
    candidates = sorted({0.0, min(cap, h), min(cap, C - 1 / 2), cap})
    return min(candidates, key=lambda p: float(one(p, h)["rho"]))


def two(p, a=2.0):
    """Two independent streams. Rates of payment sizes are 2 and 1/3.

    The slow decay rate uses the product of the roots to avoid cancellation.
    Both positive decay weights are retained, even for large reserves.
    """
    p = checked(p, 0, LIMIT)
    a = checked(a, 1.2, 3.0)
    l2 = 0.2 * np.exp(-a * p)
    total = 0.8 + l2
    cost = 0.4 + 3 * l2
    d = C - p
    rho = cost / d
    s = 2 + B - total / d
    product = 2 * B * (1 - rho)
    fast = (s + np.sqrt(s * s - 4 * product)) / 2
    k = product / fast
    slow_weight = (fast * rho - total / d * (1 - rho)) / (fast - k)
    return dict(
        **quantities(p, total, cost, k),
        fast=fast,
        A=slow_weight,
        large=l2,
        share=l2 / total,
        volume=3 * l2 / cost,
    )


def log_ruin(row, u):
    """Log of strict ultimate ruin at capital u, stable at large u."""
    u = checked(u, 0, 10000)
    if "fast" not in row:
        return np.where(row["drift"] > 0, np.log(row["rho"]) - row["kappa"] * u, 0.0)
    return np.logaddexp(
        np.log(row["A"]) - row["kappa"] * u,
        np.log(row["rho"] - row["A"]) - row["fast"] * u,
    )


def ruin(row, u):
    return np.exp(log_ruin(row, u))


def root_or_edge(f):
    """The derivative sign goes from positive to negative in these examples."""
    if f(0.0) <= 1e-14:
        return 0.0
    if f(LIMIT) >= 0:
        return LIMIT
    return brentq(f, 0, LIMIT, xtol=1e-14)


def loading_choice(a):
    a = float(checked(a, 1.2, 3))
    return root_or_edge(
        lambda p: (
            3 * a * 0.2 * math.exp(-a * p) * (C - p) - (0.4 + 0.6 * math.exp(-a * p))
        )
    )


def coefficient_choice(a):
    a = float(checked(a, 1.2, 3))
    return root_or_edge(lambda p: a * 0.2 * math.exp(-a * p) + two(p, a)["kappa"] - B)


def fixed_choice(u, a=2.0, n=500):
    """Screen n+1 points, refine every sampled local minimum and compare endpoints.

    O(n) grid, plus bounded scalar refinements. No general global guarantee.
    """
    u = float(checked(u, 0, 10000))
    a = float(checked(a, 1.2, 3))
    if type(n) is not int or not 20 <= n <= 100000:
        raise ValueError("Use 20 to 100000 intervals.")
    if u == 0:
        return loading_choice(a)
    x = np.linspace(0, LIMIT, n + 1)

    def loss(p):
        return log_ruin(two(p, a), u)

    y = loss(x)
    candidates = [0.0, LIMIT]
    for i in np.flatnonzero((y[1:-1] <= y[:-2]) & (y[1:-1] <= y[2:])) + 1:
        result = minimize_scalar(
            loss,
            bounds=(x[i - 1], x[i + 1]),
            method="bounded",
            options={"xatol": 1e-12},
        )
        if not result.success:
            raise ArithmeticError(result.message)
        candidates.append(float(result.x))
    return min(candidates, key=lambda p: (float(loss(p)), p))


@lru_cache(maxsize=128)
def choices(u, a=2.0):
    return (loading_choice(a), fixed_choice(u, a), coefficient_choice(a))
