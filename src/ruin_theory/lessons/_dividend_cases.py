"""Small deterministic comparisons in thousands of euros. See _dividend_text.READING."""

from functools import lru_cache
import math
import numpy as np
import ruin_theory as rt
from . import _arrivals as bridge
from ._comparisons import Grid
from ._dividend_text import VIEWS
from ._portfolio import integer

CASES = {k: c for views in VIEWS.values() for k, c in views.items()}
ACCOUNT = dict(premium_rate=1.25, claim_arrival_rate=1, claim_rate=1)
SERIES = {
    "force": ("Ultimate ruin at €1,000", ("Invested", "No interest")),
    "growth": ("First claim causes ruin", ("Invested", "No interest")),
    "defect": ("Reaching the level", ("All paths", "Eventual failures")),
    "hazard": ("Fail before gaining €1,000", ("All reaching x", "Also fail eventually")),
    "delay": ("First interval only", ("Nominal", "Present value")),
    "policy": ("Expected present value", ("All visits", "First visit")),
    "basis": ("Mean amount per visit", ("Cash", "Accumulated")),
    "boundary": ("Expected lifetime payments", ("Cash", "Accumulated")),
}


def _phi(x):
    return 1 - 0.8 * np.exp(-0.2 * x)


def _discounted(b):
    """Fixed policy, r=.05. Solve c H''+(c−1−r) H'−r H = 0.

    Normalise H(0)=1 and H'(0)=(1+r)/c. Matching unit marginal
    payout at b gives H(1)/H'(b). Discounted first hit is H(1)/H(b).
    """
    r, c = 0.05, 1.25
    d = math.sqrt((c - 1 - r) ** 2 + 4 * c * r)
    p, m = (1 + r - c + d) / (2 * c), (1 + r - c - d) / (2 * c)
    a = ((1 + r) / c - m) / (p - m)

    def h(x):
        return a * math.exp(p * x) + (1 - a) * math.exp(m * x)

    derivative = p * a * math.exp(p * b) + m * (1 - a) * math.exp(m * b)
    return h(1) / derivative, c * h(1) / ((1 + r) * h(b))


def _row(key, v):
    if key == "force":
        p = rt.ultimate_ruin_exponential_interest_force(1, interest_force=v / 100, **ACCOUNT)
        base = 0.8 * math.exp(-0.2)
        return p, base, 5 * math.log(base / p)
    if key == "growth":
        t = v / 12
        cash = 1 + 26 * math.expm1(0.05 * t)
        return math.exp(-cash), math.exp(-1 - 1.25 * t), cash
    if key in ("defect", "hazard"):
        x = v / 1000
        s = rt.maximum_before_default_survival(x, _phi)
        if key == "defect":
            return s, (s - 0.2) / 0.8, 0.2 / s
        later = rt.maximum_before_default_survival(x + 1, _phi)
        return 1 - later / s, 1 - (later - 0.2) / (s - 0.2), math.log(s / later)
    if key == "delay":
        t = v / 12
        cash = 1.25 * (t - 1.6)
        pv = 1.25 * math.exp(-0.08) * (-math.expm1(-0.05 * (t - 1.6))) / 0.05
        return cash, pv, 1 - pv / cash
    if key == "policy":
        total, first = _discounted(v / 1000)
        return total, first, 1 - first / total
    if key == "basis":
        force = v / 100
        cash = 1.25 + 3 * force
        reward = rt.barrier_dividend_payment_mean(
            claim_arrival_rate=1, interest_force=force, dividend_rate=cash
        )
        return cash, reward, reward / cash - 1
    if key == "boundary":
        b = v / 1000
        d = 1.25 + 0.05 * b
        a = rt.barrier_dividend_analytic_exponential_interest_force(
            initial_capital=1, barrier=b, interest_force=0.05, dividend_rate=d, **ACCOUNT
        )
        cash = a.hit_probability * d / (1 - a.continuation_probability)
        return cash, a.expected_dividends, a.hit_probability / cash
    raise ValueError("unknown experiment")


def _slider(key):
    if key not in CASES:
        raise ValueError("unknown experiment")
    return CASES[key].slider


@lru_cache(maxsize=len(CASES))
def grid(key):
    """Fixed grids, two displayed series and one separately assessed quantity."""
    if key in VIEWS["V02"]:
        return bridge.grid(key)
    label, lo, hi, step, _ = _slider(key)
    x = np.arange(lo, hi + 1, step)
    title, labels = SERIES[key]
    money = key in ("delay", "policy", "basis", "boundary")
    return Grid(
        title,
        label,
        "Amount (€1,000)" if money else "Probability",
        x,
        labels,
        np.array([_row(key, int(v))[:2] for v in x]).T,
        unit="money" if money else "prob",
    )


def target(key, v):
    """Check the slider units before evaluating a conditional task."""
    if key in VIEWS["V02"]:
        return bridge.target(key, v)
    label, lo, hi, step, _ = _slider(key)
    v = integer(v, label, lo, hi)
    if (v - lo) % step:
        raise ValueError("choose a slider position")
    return float(_row(key, v)[2])
