"""Bounded classroom experiments. Monetary quantities use thousands of euros.

See _lattice_text.READING for references. Each row returns displayed series
and a separate derived answer. Use independent checks in the D notebooks.
"""

from functools import lru_cache
import math

import numpy as np
from scipy.stats import poisson

import ruin_theory as rt
from ._comparisons import Grid
from ._portfolio import integer
from ._lattice_text import VIEWS

CASES = {k: c for views in VIEWS.values() for k, c in views.items()}
LAW = (0.5, 0.25, 0, 0.25)


def desk(n, u=1):
    """D01–02. Propagate after removing all previous strict deficits."""
    return rt.finite_time_discrete_time_ruin(
        [LAW] * n, premiums=[1] * n, initial_capital=u, return_result=True
    )


def enclosure(m, u):
    """D04. Every omitted loss kills even after rounding down."""
    step = 1 / m

    def rows(method):
        law = rt.discretize(rt.exponential(1), to=7, step=step, method=method)
        return [law.pmf] * 2

    return rt.finite_time_discrete_time_bounds(
        rows("upper"), rows("lower"), premiums=[1.25] * 2, initial_capital=u, grid_step=step
    ).ruin_probability_interval


def ledger(rate, timing):
    """D05. Accumulation factors include the time-zero entry."""
    rates = [rate] * 3
    a = rt.discount_factors_from_interest(rates)[1:]
    income = rt.discounted_premiums([1] * 3, rates, timing=timing)
    return 1 + np.cumsum(income - np.array([2, 1.2, 0]) / a)


def weak(c, u):
    """D07. Finite support makes the zero-drift boundary explicit."""
    laws = [[0.6, 0, 0.4]] * 3
    premium = [1, c, 1]
    roots = rt.period_lundberg_roots_from_pmf(laws, premiums=premium)
    upper = rt.finite_time_lundberg_bounds(roots, initial_capital=u)
    risk = rt.finite_time_discrete_time_ruin(laws, premiums=premium, initial_capital=u)
    return risk, upper.bounds[-1], upper.adjustment_coefficients[-1]


def exchange(w, shared):
    """D08. All three marginals have hit probability 0.4. At most 8 rows."""
    extreme = [0.6, 0, 0, 0.4] if shared else [0, 0.8, 0.2, 0]
    law = (1 - w) * np.array([0.216, 0.432, 0.288, 0.064]) + w * np.array(extreme)
    paths, p = rt.exchangeable_bernoulli_claim_scenarios(law, claim_amount=2)
    result = rt.finite_time_dependent_discrete_time_ruin(
        paths, p, premiums=[1] * 3, initial_capital=1, return_result=True
    )
    return result.ruin_probability, law


def unit_claims(t, rate):
    """D09. Continuous monitoring and annual reviews with the same bills."""
    continuous = rt.finite_time_ruin_discrete(
        [0, 1],
        initial_capital=0,
        premium_rate=1,
        claim_arrival_rate=rate,
        horizon=t,
        method="inventory",
    )
    rows = [poisson.pmf(np.arange(t + 1), rate)] * t
    annual = rt.finite_time_discrete_time_ruin(rows, premiums=[1] * t)
    return continuous, annual


def pause(d, rate):
    """D10. The plateau separates first reaching 1 from first exceeding it."""

    def boundary(t):
        return 0.5 + 0.5 * (min(t, 1) + max(0, t - 1 - d))

    return tuple(
        rt.finite_time_ruin_discrete_boundary_function(
            [0, 1], boundary=boundary, horizon=2.5, claim_arrival_rate=rate, convention=rule
        )
        for rule in ("negative", "nonpositive")
    )


def _row(key, v):
    if key in ("review", "tie"):
        r = desk(v)
        p = r.ruin_probability
        if key == "tie":
            q = desk(v, 0).ruin_probability
            return p, q, (q - p) / (1 - p)
        full = np.array([1.0])
        for _ in range(v):
            full = np.convolve(full, LAW)
        return p, full[v + 2 :].sum(), r.ruin_time_probabilities[-1] / r.survival_probabilities[-2]
    if key in ("repair", "resetfund"):
        r = desk(v)
        if key == "repair":
            f = rt.ruin_deficit_cdf(r, period=v - 1, thresholds=[1])[0]
            s = rt.surplus_cdf_given_survival(r, period=v - 1, thresholds=[1])[0]
            return f, s, (1 - f) * r.ruin_time_probabilities[-1]
        a, b = rt.surplus_cdf_given_survival(r, period=v - 1, thresholds=[0, 1])
        return a, b, a + b
    if key in ("refine", "benchmark"):
        m, u = (v, 1) if key == "refine" else (4, v / 1000)
        a, b = enclosure(m, u)
        return (
            a,
            b,
            (
                (b - a) / 2
                if key == "refine"
                else math.exp(-u - 1.25) + (u + 1.25) * math.exp(-u - 2.5)
            ),
        )
    if key in ("accrue", "buffer"):
        i = v / 100
        end = ledger(i, "end")
        if key == "buffer":
            return (*end, max(0, -end.min()))
        return tuple(ledger(i, t)[1] * (1 + i) ** 2 for t in ("beginning", "end", "middle"))
    if key in ("premium", "capital"):
        c, u = (v / 1000, 1) if key == "premium" else (0.9, v / 1000)
        p, b, r = weak(c, u)
        if key == "premium":
            floor = math.log1p(0.4 * math.expm1(0.6)) / 0.3
            return p, b, floor - 0.85 + max(0, floor - c)
        return p, b, max(0, math.ceil(4 * (math.log(2) / r - u)))
    if key in ("cluster", "spread"):
        p, law = exchange(v / 100, key == "cluster")
        return p, 0.16, law @ ((np.arange(4) - 1.2) ** 2) if key == "cluster" else p / 0.4
    if key in ("clock", "ballot"):
        n, rate = (v, 1) if key == "clock" else (3, v / 100)
        p, q = unit_claims(n, rate)
        return p, q, (p - q) / p if key == "clock" else poisson.pmf(1, 3 * rate) * (2 / 3) / (1 - p)
    d, rate = (v / 12, 1) if key == "flat" else (0.5, v / 100)
    p, q = pause(d, rate)
    return p, q, d / (2.5 * math.e) if key == "flat" else math.exp(-2.5 * rate) * (1.5 + 2.5 * rate)


SERIES = {
    "review": ("First failure and closing deficits", ("Ever failed", "Negative at close")),
    "tie": ("The cost of failing at equality", ("Below zero", "At or below")),
    "repair": ("Two groups at threshold 1", ("Deficit ≤ 1", "Surplus ≤ 1")),
    "resetfund": ("Surviving balances", ("Balance = 0", "Balance ≤ 1")),
    "refine": ("Two reviews on finer grids", ("Lower risk", "Upper risk")),
    "benchmark": ("One fixed monetary grid", ("Lower risk", "Upper risk")),
    "accrue": ("Year two in closing money", ("Beginning", "End")),
    "buffer": ("Present values without support", ("Year 1", "Year 2", "Year 3")),
    "premium": ("One premium changes", ("Exact risk", "Bound")),
    "capital": ("Capital and a fixed weak year", ("Exact risk", "Bound")),
    "cluster": ("Synchronous losses", ("Mixture", "Independent")),
    "spread": ("Balancing the loss count", ("Mixture", "Independent")),
    "clock": ("Same claims, different inspections", ("Continuous", "Annual")),
    "ballot": ("Three years at different rates", ("Continuous", "Annual")),
    "flat": ("A pause at integer funds", ("Below zero", "At or below")),
    "slope": ("A six-month pause", ("Below zero", "At or below")),
}


def _slider(key):
    if key not in CASES:
        raise ValueError("unknown discrete experiment")
    return CASES[key].slider


@lru_cache(maxsize=len(CASES))
def grid(key):
    """Small deterministic tables. No stochastic sampling or extrapolation."""
    label, lo, hi, step, _ = _slider(key)
    x = np.arange(lo, hi + 1, step)
    title, labels = SERIES[key]
    money = key in ("accrue", "buffer")
    return Grid(
        title,
        label,
        "Balance (€1,000)" if money else "Probability",
        x,
        labels,
        np.array([_row(key, int(v))[:-1] for v in x]).T,
        unit="money" if money else "prob",
        kind="dots"
        if key in ("capital", "review", "tie", "repair", "resetfund", "refine", "premium", "clock")
        else "line",
    )


def target(key, v):
    """Grade only attainable slider positions, in the declared input units."""
    label, lo, hi, step, _ = _slider(key)
    v = integer(v, label, lo, hi)
    if (v - lo) % step:
        raise ValueError("choose a slider position")
    return float(_row(key, v)[-1])
