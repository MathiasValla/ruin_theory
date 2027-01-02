"""Small synthetic accounts for A and its V02 bridge. See _arrival_text.READING.

All plots show probabilities. Each case returns the two plotted series and a
separate conditional probability or expectation, graded on the slider grid.
"""

from functools import lru_cache
import math

import numpy as np
from scipy.stats import poisson

import ruin_theory as rt
from ._arrival_text import VIEWS
from ._comparisons import Grid
from ._portfolio import integer

CASES = {k: c for views in VIEWS.values() for k, c in views.items()}
SERIES = {
    "quiet": ("A claim within six months", ("Erlang", "Exponential")),
    "fatal": ("Failure at the first claim", ("Erlang", "Exponential")),
    "stage": ("A bill above €1,000", ("Two stages allowed", "Exponential")),
    "layer": ("Chance of piercing the layer", ("Two stages allowed", "Exponential")),
    "first": ("At least one by this date", ("Quadratic", "Linear")),
    "median": ("At least two by this date", ("Quadratic", "Linear")),
    "goal": ("Reaching the target", ("Win", "Uninterrupted")),
    "restart": ("Win or stay solvent forever", ("Win", "Never ruined")),
    "runway": ("Failure at the earliest date", ("Rate 1.5", "Rate 1")),
    "later": ("Failure by the deadline", ("All exits", "First atom")),
    "race": ("First deficit by year one", ("Any event", "Event one")),
    "memory": ("A claim before support", ("Erlang", "Exponential")),
}


def _race(r):
    """First passage at odd steps. The omitted probability is below P(Pois(3)>31).

    With j injections and j+1 claims, a first hit requires a nonnegative
    bridge followed by a claim. Reflection gives the Catalan multiplicity.
    """
    j = np.arange(16)
    multiplicity = np.array([math.comb(2 * i, i) // (i + 1) for i in range(16)])
    marks = multiplicity * (r / (1 + r) ** 2) ** j / (1 + r)
    hits = marks * poisson.sf(2 * j, 1 + r)
    return hits.sum(), hits[0], hits[1] / hits.sum()


def _row(key, v):
    if key == "quiet":
        x = v / 12

        def residual(a):
            return math.exp(-2 * a) * (1 + 2 * (x + a)) / (1 + 2 * x)

        return 1 - residual(0.5), -math.expm1(-0.5), 1 - residual(0.5) / residual(0.25)
    if key == "fatal":
        t = 2 - v / 1000
        wait = rt.erlang(2, 2)
        return wait.cdf(t), -math.expm1(-t), wait.cdf(t) / wait.cdf(2)
    if key in ("stage", "layer"):
        p, d = (v / 100, 1) if key == "stage" else (0.5, v / 1000)
        r = 1 + p
        law = rt.phase_type([1, 0], [[-r, p * r], [0, -r]])
        answer = (
            p * r / (1 + p * r) if key == "stage" else (1 + p + p * r * d) / (r * (1 + p * r * d))
        )
        return law.survival(d), math.exp(-d), answer
    if key in ("first", "median"):
        t = v / 12
        q = rt.inhomogeneous_poisson_ospp(lambda s: 3 * s**2).conditional_cdf(t, 1)
        if key == "first":
            a = 1 - (1 - q) ** 3
            return a, 1 - (1 - t) ** 3, 3 * q * (1 - q) ** 2 / a
        a, b = (x * x * (3 - 2 * x) for x in (q, t))
        return a, b, a / (a + b)
    if key in ("goal", "restart"):
        u, b = (1, v / 1000) if key == "goal" else (v / 1000, 3)

        def phi(x):
            return 1 - 0.8 * np.exp(-0.2 * x)

        win = rt.win_first_probability_from_non_ruin(u, b - u, phi)
        if key == "goal":
            clear = math.exp(-(b - u) / 1.25)
            return win, clear, 1 - clear / win
        return win, phi(u), win * (1 - phi(b)) / (1 - phi(u))
    if key == "runway":
        x = v / 1000
        mass = math.exp(-1.5 * x)
        return mass, math.exp(-x), 1.5 * x * mass / (1 - mass)
    if key == "later":
        account = rt.DualRiskProcess(1, 1, 1.5, rt.exponential(1))
        mass = rt.dual_poisson_exponential_ruin_time_atom(account)
        cdf = float(rt.dual_poisson_exponential_ruin_time_cdf(account, v / 12))
        return cdf, mass, (cdf - mass) / (1 - mass)
    if key == "race":
        return _race(v / 10)
    if key == "memory":
        weight = 2 * v / 12
        q = 2 / 3
        return (weight * q + q * q) / (1 + weight), 0.5, weight / (weight + q)
    raise ValueError("unknown experiment")


def _slider(key):
    if key not in CASES:
        raise ValueError("unknown experiment")
    return CASES[key].slider


@lru_cache(maxsize=len(CASES))
def grid(key):
    """Tabulate all admissible settings. Lines only guide the eye."""
    label, lo, hi, step, _ = _slider(key)
    x = np.arange(lo, hi + 1, step)
    title, labels = SERIES[key]
    return Grid(
        title, label, "Probability", x, labels, np.array([_row(key, int(v))[:2] for v in x]).T
    )


def target(key, v):
    """Answer on a valid setting. A02 layer is in thousands of euros."""
    label, lo, hi, step, _ = _slider(key)
    v = integer(v, label, lo, hi)
    if (v - lo) % step:
        raise ValueError("choose a slider position")
    return float(_row(key, v)[2])
