"""Finite insurance examples. Money is in thousands of euros.

Lefèvre pp. 26–29, 35–38. Asmussen & Albrecher (2010), XVI.2c and
XVI.4. The exercises use fixed small grids. The public actuarial functions
do the compounding, quantile calculations, payment transforms and root finding.
"""

from functools import lru_cache

import numpy as np
import ruin_theory as rt
from ._comparisons import Grid
from ._portfolio import integer

BILLS = np.array([0.5, 1, 1, 1.5, 2, 3])
COUNTS = ("Binomial", "Poisson", "Neg. binomial")


@lru_cache(maxsize=3)
def annual(model=0):
    """F04 severities, mean count two. Only the binomial grid is complete."""
    laws = (
        dict(name="binomial", n=4, p=0.5),
        {"name": "poisson", "lambda": 2},
        dict(name="negative_binomial", r=2, p=0.5),
    )
    law = laws[integer(model, "law", 0, 2)]
    return rt.panjer_recursion([0, 0.5, 0, 0.5], law, grid_step=0.5, max_aggregate=12)


def stress(bp):
    """Transfer bp / 10000 from zero to the maximum on the complete support."""
    shift = integer(bp, "basis points", 0, 625) / 10000
    a = annual()
    p = a.pmf.copy()
    p[0] -= shift
    p[-1] += shift
    return rt.AggregateDistribution(a.grid, p)


def payments(d=1000, cap=1500, index=100, franchise=False):
    """Integer euros at the contract boundary. Both limits apply before sharing."""
    d = integer(d, "deductible", 0)
    cap = integer(cap, "limit", 1)
    index = integer(index, "price index", 1)
    return (
        rt.coverage_transform(BILLS * 10 * index, deductible=d, limit=cap, franchise=franchise)
        / 1000
    )


def treaty(q, eta=1 / 3):
    """Match expected cessions, then solve both compound Poisson equations.

    q is an integer percentage. Report no rate at or below break-even. Work
    on a bounded range to keep the retained payment strictly positive.
    """
    share = integer(q, "ceded percentage", 0, 90) / 100
    if not np.isfinite(eta) or not 0 <= eta <= 1:
        raise ValueError("Choose a loading between zero and one.")
    d = max(2 - 3 * share, 1.5 * (1 - share))
    bills = np.array([1.0, 2.0])
    net = 2 - (1 + eta) * 1.5 * share
    margin = 0.5 - eta * 1.5 * share

    def root(retained):
        if margin <= 1e-14:
            return None
        process = rt.CramerLundbergProcess(
            initial_capital=3,
            premium_rate=net,
            claim_arrival_rate=1,
            claim_distribution=rt.empirical(retained),
        )
        return rt.adjustment_coefficient(process)

    return d, margin, root((1 - share) * bills), root(rt.coverage_transform(bills, limit=d))


def price(d):
    """Annual and per-claim pure premiums at a common nonnegative attachment."""
    a = annual()
    global_cost = a.pmf @ rt.coverage_transform(a.grid, deductible=d)
    local_cost = 2 * np.mean(rt.coverage_transform([0.5, 1.5], deductible=d))
    return global_cost, local_cost


@lru_cache(maxsize=15)
def grid(mode):
    """Cache only the 15 fixed teaching grids. No fitted or random quantities."""

    def frame(title, xlabel, x, labels, values, unit="money", kind="line", ylabel=None):
        axis = ylabel or ("Probability" if unit == "prob" else "Amount (€1,000)")
        return Grid(title, xlabel, axis, np.array(x), labels, np.array(values), unit, kind=kind)

    if mode == "tails":
        x = annual().grid
        return frame(
            "Strict annual tails",
            "Threshold (€1,000)",
            x,
            COUNTS,
            [annual(i).survival(x) for i in range(3)],
            "prob",
            "steps",
        )
    if mode == "dispersion":
        x = np.arange(0, 1001, 50)
        return frame(
            "Variance at fixed mean",
            "Half-spread (€)",
            x,
            COUNTS,
            [v + 2 * (x / 1000) ** 2 for v in (1, 2, 4)],
            "var",
            ylabel="Variance (€1,000 squared)",
        )
    if mode == "silent":
        x = np.arange(0, 101, 5)
        z = x / 100
        return frame(
            "No positive payment",
            "Zero payment chance (%)",
            x,
            COUNTS,
            [((1 + z) / 2) ** 4, np.exp(2 * (z - 1)), (2 - z) ** -2],
            "prob",
        )
    a = annual()
    if mode in ("quantile", "shock"):
        shock = mode == "shock"
        x = np.arange(0, 401, 10) if shock else np.arange(80, 100)
        pairs = [(stress(int(i)), 0.95) if shock else (a, i / 100) for i in x]
        return frame(
            "Risk after a mass transfer" if shock else "The upper tail budget",
            "Transfer (basis points)" if shock else "Confidence (%)",
            x,
            ("VaR", "TVaR"),
            [[b.ppf(p) for b, p in pairs], [b.tail_value_at_risk(p) for b, p in pairs]],
            kind="dots",
        )
    if mode == "objective":
        x = np.arange(0, 6.01, 0.25)
        return frame(
            "A variational check",
            "Trial threshold (€1,000)",
            x,
            ("95% objective", "Minimum"),
            [
                x + np.array([price(t)[0] for t in x]) / 0.05,
                np.full_like(x, a.tail_value_at_risk(0.95)),
            ],
        )
    if mode in ("deductible", "limit", "inflation"):
        label, x, param = {
            "deductible": ("Deductible (€)", np.arange(0, 2501, 125), "d"),
            "limit": ("Limit (€)", np.arange(250, 3251, 125), "cap"),
            "inflation": ("Price index", np.arange(80, 141, 2), "index"),
        }[mode]
        return frame(
            "Mean payment per loss",
            label,
            x,
            ("Ordinary", "Franchise"),
            [[payments(**{param: int(i)}, franchise=f).mean() for i in x] for f in (False, True)],
            kind="dots",
        )
    if mode in ("match", "rates"):
        x = np.arange(0, 91, 5)
        d, m, quota, layer = np.array([treaty(int(q)) for q in x]).T
        if mode == "match":
            return frame(
                "Equal expected recoveries",
                "Share ceded (%)",
                x,
                ("Attachment", "Mean ceded"),
                [d, 1.5 * x / 100],
                kind="dots",
            )
        return frame(
            "Adjustment coefficients",
            "Share ceded (%)",
            x,
            ("Quota share", "Excess of loss"),
            [quota, layer],
            "rate",
            "dots",
            "Rate per €1,000",
        )
    if mode == "price":
        x = np.arange(25, 86, 2)
        return frame(
            "Is the treaty affordable?",
            "Loading (%)",
            x,
            ("Net premium", "Retained mean"),
            [2 - 0.9 * (1 + x / 100), np.full(len(x), 0.6)],
        )
    if mode in ("split", "annual", "slope"):
        x = np.arange(0, 6.01, 0.25)
        if mode == "split":
            return frame(
                "One year, two claims",
                "Attachment (€1,000)",
                x,
                ("Annual", "Per claim"),
                [np.maximum(2 - x, 0), np.maximum(0.5 - x, 0) + np.maximum(1.5 - x, 0)],
            )
        if mode == "annual":
            return frame(
                "Pure premium per year",
                "Attachment (€1,000)",
                x,
                ("Annual", "Per claim"),
                np.array([price(t) for t in x]).T,
            )
        return frame(
            "Marginal price reductions",
            "Attachment (€1,000)",
            x,
            ("From left", "From right"),
            [a.pmf @ (a.grid[:, None] >= x), a.survival(x)],
            "prob",
            "dots",
        )
    raise ValueError("Unknown contract experiment.")
