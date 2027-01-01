"""Finite-horizon experiments. Years and EUR thousands, strict first deficit.

See Asmussen & Albrecher V.1 and XII.1, Loisel (2005) Theorems 1 and 7.
The common simulation and three-claim ledger are teaching designs.
"""

from functools import lru_cache

import numpy as np
from scipy.integrate import quad
import ruin_theory as rt
from ._comparisons import Grid
from ._portfolio import integer, portfolio

N = 4000
SEED = 602
BASE = portfolio()
ULT = float(rt.ultimate_ruin_exponential(BASE))
PARAMS = dict(premium_rate=1.25, claim_arrival_rate=1.0, claim_rate=1.0)


@lru_cache(maxsize=1)
def cohort():
    """Common random numbers across deadlines. O(N λ T) expected storage."""
    rng = np.random.default_rng(SEED)
    paths = [rt.simulate_path(BASE, 20, seed=rng, stop_at_ruin=False) for _ in range(N)]
    return rt.gerber_shiu_from_paths(paths), paths


def history(capital=3.0, end=6.0):
    """Fixed teaching ledger with jumps at 1, 1.5 and 4. Include the endpoint."""
    if not np.isfinite(capital) or capital < 0 or not 0 < end <= 6:
        raise ValueError("Require finite nonnegative reserve and 0 < T ≤ 6.")
    dates = np.array([1.0, 1.5, 4.0])
    sizes = np.array([5.5, 1.25, 3.0])
    sizes = sizes[dates <= end]
    dates = dates[dates <= end]
    t = np.r_[0, np.repeat(dates, 2), end]
    r = capital + 1.25 * t - np.r_[0, 0, np.repeat(sizes.cumsum(), 2)]
    tau = float(t[r < 0][0]) if np.any(r < 0) else None
    return rt.SimulationPath(t, r, dates, sizes, tau, end, capital, 1.25)


def risk(t):
    return rt.finite_time_ruin_exponential(BASE, 3, float(t), epsabs=1e-11)


@lru_cache(maxsize=128)
def transform(t, delta):
    """Integrate by parts against the finite ruin CDF. Unit penalty."""
    if not np.isfinite([t, delta]).all() or min(t, delta) < 0:
        raise ValueError("Use a nonnegative finite horizon and discount.")
    if delta == 0:
        return risk(t)
    integral = quad(lambda x: np.exp(-delta * x) * risk(x), 0, t, epsabs=1e-10)[0]
    return np.exp(-delta * t) * risk(t) + delta * integral


def life(delta):
    return float(rt.gerber_shiu_exponential_closed_form(BASE, discount_rate=delta))


def events(t):
    r, _ = cohort()
    return r.ruin_times <= t


def penalty(t, delta, cap=None):
    """Censor before averaging and use all N exposures in the denominator."""
    r, _ = cohort()
    ok = events(t)
    d = r.deficits_at_ruin[ok]
    values = np.exp(-delta * r.ruin_times[ok]) * (d if cap is None else np.minimum(d, cap))
    return values.sum() / N


def red_sample(u):
    """Mean over all paths. Positive slope makes every negative stretch linear."""
    _, paths = cohort()
    # Shift the entire continued path, including every recovery.
    return np.mean(
        [
            rt.red_time_metrics_from_path(p, reserve_shift=u - 3).time_in_red
            for p in paths
            if p.minimum_reserve < 3 - u
        ]
    )


def duration(u=3.0, end=6.0):
    return rt.red_time_metrics_from_path(history(u, end)).time_in_red


def area(u=3.0):
    return rt.red_time_metrics_from_path(history(u)).negative_area


def slope(h):
    if not np.isfinite(h) or not 0 < h <= 3:
        raise ValueError("Choose a positive step no larger than the reserve.")
    return (area(3 + h) - area(3 - h)) / (2 * h)


def second_book(u):
    return rt.expected_negative_area_exponential(
        6 - u, premium_rate=1.25, claim_arrival_rate=0.75, claim_rate=1.0
    )


@lru_cache(maxsize=15)
def grid(mode):
    """One finite grid per exercise. Monetary axes use thousands of euros."""
    years = np.arange(1, 21)
    money = "Amount (€1,000)"
    reserve = "Reserve (€1,000)"

    def frame(title, xlabel, x, labels, y, unit="prob", axis="Probability", kind="line"):
        return Grid(title, xlabel, axis, np.asarray(x), labels, np.array(y), unit, kind=kind)

    if mode in ("bins", "timing", "restricted", "excess", "fatal"):
        r, _ = cohort()
        tau = r.ruin_times
        if mode == "bins":
            counts = np.diff([0] + [np.count_nonzero(tau <= t) for t in years])
            return frame(
                "First deficits by year",
                "Year ending",
                years,
                ("Observed", "Exact"),
                [counts / N, np.diff([0] + [risk(t) for t in years])],
                kind="dots",
            )
        if mode == "timing":
            return frame(
                "Two conditioning events",
                "Deadline (years)",
                years,
                ("By deadline", "Ever"),
                [
                    [tau[tau <= t].mean() for t in years],
                    np.full(20, float(rt.expected_time_to_ruin_exponential(BASE))),
                ],
                "time",
                "Mean time (years)",
            )
        if mode == "restricted":
            return frame(
                "Observation ends at T",
                "Deadline (years)",
                years,
                ("Observed time", "Failure term"),
                [
                    [np.minimum(tau, t).mean() for t in years],
                    [tau[tau <= t].sum() / N for t in years],
                ],
                "time",
                "Years per insurer",
            )
        if mode == "excess":
            x = np.arange(17) / 4
            ok = events(10)
            return frame(
                "Tails among failures by year 10",
                money,
                x,
                ("Deficit", "Fatal bill", "Exp(1)"),
                [
                    [(a[ok] > v).mean() for v in x]
                    for a in (r.deficits_at_ruin, r.claim_causing_ruin)
                ]
                + [np.exp(-x)],
                kind="dots",
            )
        return frame(
            "The fatal payment",
            "Deadline (years)",
            years,
            ("Prior reserve", "Fatal bill"),
            [
                [a[events(t)].mean() for t in years]
                for a in (r.surplus_before_ruin, r.claim_causing_ruin)
            ],
            "money",
            money,
        )
    if mode == "jump":
        x = np.arange(0, 4.01, 0.25)
        return frame(
            "First claim at year 1",
            reserve,
            x,
            ("Before", "After"),
            [x + 1.25, x - 4.25],
            "money",
            money,
        )
    if mode == "discount":
        x = np.arange(21)
        return frame(
            "Discounted unit penalty",
            "Annual rate (%)",
            x,
            ("Ten years", "Lifetime"),
            [[transform(10, d / 100) for d in x], [life(d / 100) for d in x]],
            "factor",
            "Expected factor",
        )
    if mode == "cap":
        x = np.arange(1, 21) / 4
        return frame(
            "Discounted capped deficit",
            "Cap (€1,000)",
            x,
            ("Simulation", "Theory"),
            [[penalty(10, 0.05, b) for b in x], transform(10, 0.05) * (-np.expm1(-x))],
            "money",
            money,
        )
    if mode == "omitted":
        return frame(
            "Discounted deficit at 5%",
            "Deadline (years)",
            years,
            ("Simulation", "Theory", "Lifetime"),
            [
                [penalty(t, 0.05) for t in years],
                [transform(t, 0.05) for t in years],
                np.full(20, life(0.05)),
            ],
            "money",
            money,
        )
    if mode == "cut":
        x = np.arange(1, 25) / 4
        return frame(
            "Occupation to the deadline",
            "Deadline (years)",
            x,
            ("Time in red", "Elapsed"),
            [[duration(3, t) for t in x], x],
            "time",
            "Years",
        )
    if mode == "exposure":
        x = np.arange(13) / 2
        return frame(
            "Mean occupation over all insurers",
            reserve,
            x,
            ("20 years", "Lifetime"),
            [[red_sample(u) for u in x], rt.expected_time_in_red_exponential(x, **PARAMS)],
            "time",
            "Years",
        )
    if mode == "spells":
        x = np.arange(25) / 4
        return frame(
            "Occupation over six years",
            reserve,
            x,
            ("Total", "Years 1–2"),
            [[duration(u) for u in x], [duration(u, 2) for u in x]],
            "time",
            "Years",
        )
    if mode == "shortfall":
        x = np.arange(25) / 4
        return frame(
            "Cost of a continuing deficit",
            reserve,
            x,
            ("Area", "Linear forecast"),
            [[area(u) for u in x], area() - duration() * (x - 3)],
            "area",
            "€1,000 × years",
        )
    if mode == "slope":
        x = np.arange(1, 41) / 20
        return frame(
            "Sensitivity on one history",
            "Step (€1,000)",
            x,
            ("Central slope", "Derivative"),
            [[slope(h) for h in x], np.full(len(x), -duration())],
            "time",
            "Years",
        )
    if mode == "budget":
        x = np.arange(25) / 4
        return frame(
            "A shared capital budget",
            "First reserve (€1,000)",
            x,
            ("Book A", "Book B", "Total"),
            [
                (a := rt.expected_negative_area_exponential(x, **PARAMS)),
                (b := second_book(x)),
                a + b,
            ],
            "area",
            "Expected €1,000 × years",
        )
    raise ValueError("Unknown horizon view.")


def target(mode, v):
    """Independent question for each allowed integer control value."""
    v = integer(v, "control", 0)
    u = v / 1000
    if mode == "bins":
        return (risk(v) - risk(v - 1)) / (1 - risk(v - 1))
    if mode == "timing":
        return 1 - risk(v) / ULT
    if mode == "restricted":
        return np.mean(events(v))
    if mode == "jump":
        return np.exp(-1.25 - u)
    if mode == "excess":
        return (1 + u) * np.exp(-u)
    if mode == "fatal":
        ok = events(v)
        r, _ = cohort()
        return r.deficits_at_ruin[ok].std(ddof=1) / np.sqrt(ok.sum()) * 1000
    if mode == "discount":
        return life(v / 100) / ULT
    if mode == "cap":
        return transform(10, 0.05) * np.exp(-u)
    if mode == "omitted":
        return np.exp(-0.05 * v) * (ULT - risk(v))
    if mode == "spells":
        return duration(u) - duration(u, 4)
    if mode == "cut":
        return max(0, -history(3, v / 4).terminal_reserve) / 1.25
    if mode == "exposure":
        return float(
            rt.expected_time_in_red_exponential(u, **PARAMS) / rt.ultimate_ruin_exponential(BASE, u)
        )
    if mode == "shortfall":
        return area(u) - area(u + 0.5)
    if mode == "slope":
        return (area(3 + u) - area()) / u
    if mode == "budget":
        return 0.4 * second_book(u) - 0.2 * rt.expected_negative_area_exponential(u, **PARAMS)
    raise ValueError("Unknown horizon task.")
