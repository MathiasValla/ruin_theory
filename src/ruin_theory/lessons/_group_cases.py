"""Two-line comparison grids. Sources and restrictions are in _group_text."""

from functools import lru_cache
import math
import numpy as np
from scipy.stats import binom, poisson
import ruin_theory as rt
from ._comparisons import Grid
from ._group_text import VIEWS
from ._portfolio import integer

CASES = {mode: case for views in VIEWS.values() for mode, case in views.items()}
ENV = rt.MarkovEnvironment([1.0], [[1.0]])
BILLS = {(0, 0): 0.49, (3, 0): 0.21, (0, 3): 0.21, (3, 3): 0.09}
RULES = ("any_line", "total", lambda claims, funds, k: bool(np.any(claims <= funds)))


def _value(mode, value):
    _, lo, hi, step, _ = CASES[mode].slider
    v = integer(value, mode, lo, hi)
    if (v - lo) % step:
        raise ValueError("Select an available grid point.")
    return v


@lru_cache(maxsize=6)
def paths(a=1, b=1):
    """Three separate killed recursions, with the same increments and reserves."""
    funds = [integer(v, "reserve", 0, 4) for v in (a, b)]
    return np.array(
        [
            rt.finite_time_markov_modulated_ruin(
                [BILLS], ENV, initial_capitals=funds, premiums=[1, 1], horizon=10, region=rule
            ).ruin_probabilities
            for rule in RULES
        ]
    )


def exact(q):
    """Condition on common count 0 or 1. Two shared events exhaust both tests."""
    if not math.isfinite(q) or not 0 <= q <= 1:
        raise ValueError("The shared intensity must lie in [0,1].")
    d = 1 - q
    scale = math.exp(-q - 2 * d)
    separate = 1 - scale * ((1 + d) * (1 + d + d * d / 2) + q * (1 + d))
    pooled = 1 - scale * (1 + 2 * d + 2 * d * d + (2 * d) ** 3 / 6 + q * (1 + 2 * d))
    simultaneous = 2 - 4.5 / math.e - separate
    return separate, pooled, simultaneous


def truncated(k):
    """Cap each independent stream separately and condition on all three caps."""
    k = _value("cutoff", k)
    increments = rt.common_shock_increment_pmfs(
        [
            rt.CommonShock([rate], {claim: 1.0})
            for rate, claim in ((0.4, (1, 0)), (0.4, (0, 1)), (0.6, (1, 1)))
        ],
        max_count=k,
        tail_tolerance=1e-16,
    )
    return rt.finite_time_markov_modulated_ruin(
        increments.increment_pmfs,
        ENV,
        initial_capitals=[1, 2],
        premiums=[0, 0],
        horizon=1,
        region="total",
        truncation_error_bounds=increments.truncation_error_bounds,
    )


def parameter(index):
    r = integer(index, "100R", 8, 60)
    if r % 2:
        raise ValueError("Select an even number for 100R.")
    return r / 100


def optimum(index, *, weighted=False):
    """Clip the zero of the cost derivative to the feasible interval [0,10]."""
    r = parameter(index)
    power = 2 if weighted else 1
    log_ratio = power * math.log((1 - r) / 0.6) + 2 * math.log(0.4 / r)
    return min(10.0, max(0.0, (4 + log_ratio) / (r + 0.4)))


def account(x, index):
    """Loisel II.10 with unit premium and mean. Return areas, times and risks."""
    r = np.array([parameter(index), 0.4])[:, None]
    x = np.atleast_1d(np.asarray(x, dtype=float))
    if x.ndim != 1 or not np.all((x >= 0) & (x <= 10)):
        raise ValueError("A's capital must be between zero and ten.")
    u = np.vstack([x, 10 - x])
    kw = dict(premium_rate=1.0, claim_rate=1.0)
    times = np.array(
        [
            rt.expected_time_in_red_exponential(v, claim_arrival_rate=1 - s, **kw)
            for s, v in zip(r[:, 0], u, strict=True)
        ]
    )
    return times / r, times, (1 - r) * np.exp(-r * u)


def target(mode, value):
    v = _value(mode, value)
    if mode == "dates":
        union = paths()[0, v]
        return (1 - math.sqrt(1 - union)) ** 2 / union
    if mode == "split":
        end = math.prod(binom.cdf((x + 4) // 3, 4, 0.3) for x in (v, 4 - v))
        return 1 - (1 - paths(v, 4 - v)[0, 4]) / end
    if mode == "share":
        q = v / 100
        return math.exp(q - 2) * q * (2 - q) / (1 - exact(q)[0])
    if mode == "cutoff":
        return -math.expm1(2 * poisson.logcdf(v, 0.4) + poisson.logcdf(v, 0.6))
    raise ValueError("No graded seminar targets.")


@lru_cache(maxsize=88)
def grid(mode, index=50):
    axis, lo, hi, step, _ = CASES[mode].slider
    x = np.arange(lo, hi + 1, step)
    labels = ("Separate", "Pooled", "Simultaneous")
    unit, y_label, kind = "prob", "Probability", "line"
    if mode == "dates":
        title = "Failure by the selected review"
        values = paths()[:, 1:]
        kind = "dots"
    elif mode == "split":
        title = "Failure by review four"
        values = np.array([paths(v, 4 - v)[:, 4] for v in x]).T
        kind = "dots"
    elif mode == "share":
        title = "Failure with fixed marginal counts"
        values = np.array([exact(v / 100) for v in x]).T
    elif mode == "cutoff":
        title = "Pooled failure after truncation"
        labels = ("Conditional", "Exact")
        values = np.array(
            [[truncated(k).ruin_probabilities[-1] for k in x], np.full(len(x), exact(0.6)[1])]
        )
        kind = "dots"
    else:
        area, time, risk = account(x / 10, index)
        title = {
            "area": "Expected deficit area",
            "time": "Expected time in red",
            "risk": "Ultimate ruin",
        }[mode] + f" · R = {parameter(index):.2f}"
        labels = ("A", "B")
        if mode == "area":
            unit, y_label = "area", "€1,000 × years"
            labels = ("Total", "A", "B")
            values = np.vstack([area.sum(axis=0), area])
        elif mode == "time":
            unit, y_label, values = "time", "Years", time
        else:
            values = risk
    return Grid(title, axis, y_label, x, labels, values, unit=unit, kind=kind)
