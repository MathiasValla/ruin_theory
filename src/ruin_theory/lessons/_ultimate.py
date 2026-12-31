"""Numerical experiments for U01–U05. Money is in thousands of euros.

All curves use F06's default account unless the payment law is explicitly
changed. See Asmussen & Albrecher (2010), IV.2, IV.3b and V.1.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.special import gammaincc

import ruin_theory as rt
from ._portfolio import N, SEED, cohort, integer, portfolio


RHO = 0.8
GAMMA = 1 - RHO  # per €1,000, for mean-one exponential claims
BLOCKS = {"free": 0, "large": 500, "small": 100}


def capital(target, block=0):
    """Invert IV.3b Corollary 3.2 at a whole percent. Return thousands.

    A block is a whole number of euros. Zero permits continuous amounts.
    Correct a potential floating point boundary by evaluating both neighbours.
    """
    q = integer(target, "target percent", 1, 100) / 100
    step = integer(block, "block") / 1000
    raw = max(0.0, math.log(RHO / q) / GAMMA)
    if not step or not raw:
        return raw
    n = math.floor(raw / step)
    if rt.ultimate_ruin_exponential(portfolio(), n * step) > q:
        n += 1
    return n * block / 1000


def mixture(percent):
    """Choose one exponential per payment. Keep the mean exactly one.

    The low mean is 1/2 and the high mean solves (1-p)/2 + p*m = 1.
    The classroom range keeps weights positive and rates separated.
    """
    p = integer(percent, "share", 5, 50) / 100
    severity = rt.mixture_exponential([2, 2 * p / (1 + p)], [1 - p, p])
    return rt.CramerLundbergProcess(
        initial_capital=3, premium_rate=1.25, claim_arrival_rate=1, claim_distribution=severity
    )


def partial(n):
    """Bounds at u=3 from IV.2 (2.2), omitting all counts greater than n.

    The sum conditional on k positive records is Erlang(k,1).
    The omitted probability cannot exceed P(K > n). O(n) work and space.
    """
    k = np.arange(1, integer(n, "last count", 0, 100) + 1)
    lower = float(np.sum((1 - RHO) * RHO**k * gammaincc(k, 3.0)))
    return lower, lower + RHO ** (n + 1)


@lru_cache(maxsize=1)
def samples():
    """Compare two independent estimates, each reused across capital levels."""
    u = np.arange(7)
    finite = np.mean(cohort(SEED, N).peak[:, None] > u, axis=0)
    ultimate = rt.pollaczek_khinchine_monte_carlo(portfolio(), u, n_simulations=20000, seed=202)
    return u, finite, ultimate


@lru_cache(maxsize=1)
def horizons():
    """Exact finite-time formula by quadrature, V.1 Proposition 1.3."""
    t = np.arange(0, 101)
    m = portfolio()
    return t, np.array([rt.finite_time_ruin_exponential(m, 3, i) for i in t])


@dataclass(frozen=True)
class Plot:
    title: str
    x_label: str
    y_label: str
    labels: tuple
    x: np.ndarray
    series: tuple
    focus: float
    ticks: tuple
    anchors: tuple
    kind: str = "line"

    @property
    def index(self):
        return int(np.argmin(abs(self.x - self.focus)))

    @property
    def rows(self):
        return sorted({self.index, *(int(np.argmin(abs(self.x - a))) for a in self.anchors)})

    def format(self, y):
        if 0 < y < 0.00001:
            return f"{100 * y:.2e}%"
        return f"{y:.4f}" if self.y_label == "Log probability" else f"{y:.3%}"


def tails(mode, value):
    """Compare strict survival and equilibrium survival. F04 and F03 laws."""
    x0 = integer(value, "threshold", 0, 4000) / 1000
    x = np.arange(401) / 100
    if mode == "bills":
        law = rt.empirical([0.5, 1.5])
        ordinary = (x < 0.5) * 0.5 + (x < 1.5) * 0.5
    elif mode == "memory":
        law = rt.exponential(1)
        ordinary = np.exp(-x)
    elif mode == "pareto":
        law = rt.pareto(1.5, 1 / 3)
        ordinary = np.maximum(1, 3 * x) ** -1.5
    else:
        raise ValueError("Unknown claim law")
    return Plot(
        "Two tail probabilities",
        "Threshold x (€1,000)",
        "Probability",
        ("Claim X", "Equilibrium H"),
        x,
        (ordinary, rt.integrated_tail_survival(law, x)),
        x0,
        (0, 1, 2, 3, 4),
        (0, 0.5, 1, 1.5, 4),
        "steps" if mode == "bills" else "line",
    )


def records(mode, value):
    """Count probabilities, truncation certificate or matched capital grid."""
    if mode == "paths":
        u, finite, ultimate = samples()
        return Plot(
            "Two observation horizons",
            "Capital u (€1,000)",
            "Estimated probability",
            ("10 years", "Ultimate"),
            u,
            (finite, ultimate),
            integer(value, "capital", 0, 6),
            (0, 2, 4, 6),
            (0, 1, 3, 5, 6),
            "dots",
        )
    n = integer(value, "count", 0, 40)
    k = np.arange(41)
    if mode == "count":
        return Plot(
            "Number of new records",
            "Record count k",
            "Probability",
            ("P(K = k)", "P(K > k)"),
            k,
            ((1 - RHO) * RHO**k, RHO ** (k + 1)),
            n,
            (0, 10, 20, 30, 40),
            (0, 1, 4, 10, 40),
            "dots",
        )
    if mode != "sum":
        raise ValueError("Unknown record experiment")
    return Plot(
        "Ruin at €3,000",
        "Last count included",
        "Probability",
        ("Partial sum", "Upper bound"),
        k,
        tuple(np.array([partial(i) for i in k]).T),
        n,
        (0, 10, 20, 30, 40),
        (0, 1, 4, 10, 40),
        "dots",
    )


def exact(mode, value):
    """Use the package formulas for both horizons."""
    if mode == "years":
        t, y = horizons()
        return Plot(
            "Ruin at €3,000",
            "Deadline T (years)",
            "Probability",
            ("By T", "Ultimate"),
            t,
            (y, np.full(len(t), rt.ultimate_ruin_exponential(portfolio(), 3))),
            integer(value, "year", 0, 100),
            (0, 25, 50, 75, 100),
            (0, 10, 25, 50, 100),
        )
    if mode not in ("risk", "log"):
        raise ValueError("Unknown probability scale")
    x = np.arange(201) / 10
    y = rt.ultimate_ruin_exponential(portfolio(), x)
    positive = np.exp(-GAMMA * x)
    log = mode == "log"
    return Plot(
        "Effect of initial capital",
        "Capital u (€1,000)",
        "Log probability" if log else "Probability",
        ("All accounts", "Given M > 0"),
        x,
        (np.log(y), np.log(positive)) if log else (y, positive),
        integer(value, "capital", 0, 20000) / 1000,
        (0, 5, 10, 15, 20),
        (0, 3, 5, 10, 20),
    )


def decision(mode, value):
    """Include the exact solution and its permitted neighbours on the graph."""
    block = BLOCKS[mode]
    u = capital(value, block)
    step = block / 1000 if block else 0.1
    x = np.arange(0, 25001, block or 100) / 1000
    if not block:
        x = np.unique(np.r_[x, u])
    return Plot(
        "Test the smallest reserve",
        "Capital u (€1,000)",
        "Probability",
        ("Ultimate ruin", "Target"),
        x,
        (rt.ultimate_ruin_exponential(portfolio(), x), np.full(len(x), value / 100)),
        u,
        (0, 5, 10, 15, 20, 25),
        (0, 3, max(0, u - step), u + step, 25),
        "blocks" if block else "line",
    )


def types(mode, value):
    """Compare mean-matched portfolios on the same grid, including U04's decision."""
    model = mixture(value)
    base = portfolio()
    risk = mode == "ruin"
    x = np.arange(401 if risk else 121) / 20
    if mode == "claims":
        p = value / 100
        pair = (np.exp(-x), (1 - p) * np.exp(-2 * x) + p * np.exp(-2 * p * x / (1 + p)))
    elif mode == "heights":
        pair = tuple(rt.integrated_tail_survival(m.claim_distribution, x) for m in (base, model))
    elif mode == "ruin":
        pair = (rt.ultimate_ruin_exponential(base, x), rt.ultimate_ruin_hyperexponential(model, x))
    else:
        raise ValueError("Unknown comparison")
    title = {"claims": "One payment", "heights": "One record height", "ruin": "Ultimate ruin"}[mode]
    return Plot(
        title,
        "Capital u (€1,000)" if risk else "Threshold x (€1,000)",
        "Probability",
        ("Single rate", "Two rates"),
        x,
        pair,
        10.5 if risk else 3,
        (0, 5, 10, 15, 20) if risk else (0, 1.5, 3, 4.5, 6),
        (0, 0.5, 1, 3, 10.5, 20) if risk else (0, 0.5, 1, 3, 6),
    )


EXPERIMENTS = {"U01": tails, "U02": records, "U03": exact, "U04": decision, "U05": types}
