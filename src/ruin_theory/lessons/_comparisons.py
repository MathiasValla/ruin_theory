"""Numerical teaching examples for B01–B05. All monetary inputs use €1,000.

The working account is F06 with continuous observation. See Lefèvre pp. 13–25
and Asmussen & Albrecher (2010), IV.5, IV.8 and XV.1. The matched samples
are classroom designs. We use only positive drift, without prevention.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.special import ndtri

import ruin_theory as rt
from ._portfolio import integer, portfolio
from ._ultimate import capital, mixture

LAWS = ("Exponential", "Lognormal", "Weibull", "Pareto")
COLORS = ("#2851bd", "#00817a", "#c42859", "#8a5610")
DASH = ("", "9 4", "3 4", "12 4 2 4")


@lru_cache(maxsize=2)
def coefficient(mixed=False):
    """IV.5 (5.1). Avoid the MGF poles at 1 and 1/3."""
    model = mixture(20) if mixed else portfolio()
    return rt.adjustment_coefficient(model, upper=0.25 if mixed else 0.5)


def bound_capital(q, block=0):
    """Smallest continuous or block reserve certified by IV.5 Theorem 5.2."""
    target = integer(q, "ceiling", 1, 100) / 100
    step = integer(block, "block") / 1000
    raw = -math.log(target) / 0.2
    if not step or not raw:
        return raw
    k = math.floor(raw / step)
    return step * (k + int(math.exp(-0.2 * step * k) > target))


def record_pairs(n=50_000, seed=404):
    """IV.8 Proposition 8.2. Couple inverse equilibrium CDFs with the same K.

    Expected O(n/(1-rho)) time and storage. The positive record counts are
    unbounded. bincount preserves accounts with no records.
    """
    n = integer(n, "sample size", 1)
    rng = np.random.default_rng(integer(seed, "seed"))
    k = rng.geometric(0.2, size=n) - 1
    owner = np.repeat(np.arange(n), k)
    v = rng.random(owner.size)
    spread = np.where(v <= 0.5, v, 2 * v - 0.5)
    return np.stack([np.bincount(owner, weights=h, minlength=n) for h in (v, spread)])


def four_paths(n=20_000, seed=505):
    """F05 and F08. One common Poisson clock and quantile per matched set.

    Keep maximum net losses to ten years and first passages of 3 to twenty.
    Arrays use (law, history). Expected O(4 n lambda T) work, O(4 n) space.
    Every history has its own independent sequence of dates and marks.
    """
    n = integer(n, "sample size", 1)
    rng = np.random.default_rng(integer(seed, "seed"))
    time = np.zeros(n)
    paid = np.zeros((4, n))
    peak = np.zeros_like(paid)
    tau = np.full_like(paid, np.inf)
    active = np.arange(n)
    while active.size:
        time[active] += rng.exponential(size=active.size)
        active = active[time[active] <= 20]
        if not active.size:
            break
        t = time[active]
        v = np.maximum(rng.random(active.size), np.finfo(float).tiny)
        z = -np.log1p(-v)
        marks = np.stack(
            (
                z,
                np.exp(1.2 * ndtri(v) - 0.72),
                z ** (1 / 0.6) / math.gamma(1 + 1 / 0.6),
                np.exp(z / 1.5) / 3,
            )
        )
        paid[:, active] += marks
        loss = paid[:, active] - 1.25 * t
        peak[:, active] = np.maximum(peak[:, active], np.where(t <= 10, loss, 0))
        tau[:, active] = np.minimum(tau[:, active], np.where(loss > 3, t, np.inf))
    return peak, tau


def wilson(p, n):
    """Pointwise 95% Wilson score limits as in F09. Broadcast along the grid."""
    z = 1.959963984540054
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return np.where(p == 0, 0, center - half), np.where(p == 1, 1, center + half)


@dataclass(frozen=True)
class Grid:
    """One row per horizontal position. Probabilities are stored as fractions."""

    title: str
    x_label: str
    y_label: str
    x: np.ndarray
    labels: tuple
    values: np.ndarray
    unit: str = "prob"
    limits: tuple | None = None
    reference: np.ndarray | None = None
    kind: str = "line"

    def display(self, number):
        if self.unit == "prob":
            return f"{number:.3%}"
        if self.unit == "money":
            return f"€{1000 * number:,.2f}"
        return f"{number:.5g}"

    def columns(self):
        columns = {self.x_label: self.x}
        for j, label in enumerate(self.labels):
            columns[label] = self.values[j]
            if self.limits is not None:
                columns[label + " low 95%"] = self.limits[0][j]
                columns[label + " high 95%"] = self.limits[1][j]
        if self.reference is not None:
            columns["Exponential benchmark"] = self.reference
        return columns


@lru_cache(maxsize=1)
def _four():
    return four_paths()


@lru_cache(maxsize=15)
def grid(mode):
    """Build the displayed grid once. All sliders move within a fixed cohort."""
    money = "Capital (€1,000)"
    if mode in ("root", "poles"):
        mixed = mode == "poles"
        x = np.arange(141) * 0.001 if mixed else np.arange(321) * 0.001
        r = coefficient(mixed)
        x = np.unique(np.r_[x, round(r, 12)])
        cumulant = 0.8 * x / (2 - x) + 0.2 * x / (1 / 3 - x) if mixed else x / (1 - x)
        return Grid(
            "The two intersections",
            "Trial rate r per €1,000",
            "Annual rate",
            x,
            ("Claim term", "Premium term"),
            np.array([cumulant, 1.25 * x]),
            "number",
        )
    if mode == "pareto":
        x = np.arange(1, 101)
        return Grid(
            "Testing a Pareto tail",
            "Claim threshold (€1,000)",
            "Natural log",
            x,
            ("Log lower bound", "Zero"),
            np.array([0.2 * x - 1.5 * np.log(3 * x), 0 * x]),
            "number",
        )
    if mode in ("budget", "blocks"):
        x = np.arange(1, 41)
        b = 500 if mode == "blocks" else 0
        values = np.array([[fn(q, b) for q in x] for fn in (capital, bound_capital)])
        return Grid(
            "Capital for a risk ceiling",
            "Ceiling (%)",
            "Reserve (€1,000)",
            x,
            ("Exact minimum", "Bound requires"),
            values,
            "money",
            kind="dots",
        )
    if mode in ("risk", "single", "mixed", "ratio"):
        x = np.arange(201) / 10
        m = portfolio()
        exact = rt.ultimate_ruin_exponential(m, x)
        if mode == "risk":
            return Grid(
                "Ultimate ruin and its ceiling",
                money,
                "Probability",
                x,
                ("Exact", "Upper bound"),
                np.stack([exact, rt.lundberg_bound(m, x)]),
            )
        if mode == "single":
            return Grid(
                "One exponential rate",
                money,
                "Probability",
                x,
                ("Exact", "Equivalent"),
                np.stack([exact, rt.cramer_lundberg_asymptotic(m, x)]),
            )
        m = mixture(20)
        exact = rt.ultimate_ruin_hyperexponential(m, x)
        approx = rt.cramer_lundberg_asymptotic(m, x)
        if mode == "mixed":
            return Grid(
                "Two payment groups",
                money,
                "Probability",
                x,
                ("Exact", "Equivalent"),
                np.stack([exact, approx]),
            )
        return Grid(
            "How close is close enough?",
            money,
            "Approximation / exact",
            x,
            ("Mixture", "Single rate"),
            np.stack([approx / exact, np.ones_like(x)]),
            "ratio",
        )
    if mode in ("tails", "excess"):
        x = np.arange(41) / 20
        if mode == "tails":
            y = np.stack([1.0 * (x < 1), 0.5 * (x < 0.5) + 0.5 * (x < 1.5)])
            return Grid(
                "Which bills exceed the threshold?",
                "Threshold (€1,000)",
                "Probability",
                x,
                ("Fixed", "Spread"),
                y,
                kind="steps",
            )
        y = np.stack(
            [np.maximum(1 - x, 0), 0.5 * (np.maximum(0.5 - x, 0) + np.maximum(1.5 - x, 0))]
        )
        return Grid(
            "Expected payment above retention",
            "Retention (€1,000)",
            "Excess (€1,000)",
            x,
            ("Fixed", "Spread"),
            y,
            "money",
        )
    if mode == "order":
        x = np.arange(61) / 10
        totals = record_pairs()
        p = np.stack([(totals > u).mean(axis=1) for u in x], axis=1)
        return Grid(
            "Ultimate ruin in 50,000 pairs",
            money,
            "Probability",
            x,
            ("Fixed", "Spread"),
            p,
            limits=wilson(p, 50_000),
        )
    if mode not in ("reserve", "years", "precision"):
        raise ValueError("Unknown comparison")
    peak, tau = _four()
    n = peak.shape[1]
    if mode == "reserve":
        x = np.arange(41) / 2
        p = np.stack([(peak > u).mean(axis=1) for u in x], axis=1)
        ref = np.array([rt.finite_time_ruin_exponential(portfolio(), u, 10) for u in x])
        title, axis = "Ruin within ten years", money
    elif mode == "years":
        x = np.arange(21)
        p = np.stack([(tau <= t).mean(axis=1) for t in x], axis=1)
        ref = np.array([rt.finite_time_ruin_exponential(portfolio(), 3, t) for t in x])
        title, axis = "Ruin from €3,000", "Deadline (years)"
    else:
        n = np.arange(1000, 20001, 1000)
        x = n / 1000
        p = np.cumsum(peak > 3, axis=1)[:, n - 1] / n
        ref = np.full_like(x, rt.finite_time_ruin_exponential(portfolio(), 3, 10))
        title, axis = "Ten years from €3,000", "Histories (thousands)"
    return Grid(title, axis, "Probability", x, LAWS, p, limits=wilson(p, n), reference=ref)
