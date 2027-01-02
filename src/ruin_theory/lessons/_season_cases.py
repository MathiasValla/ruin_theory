"""Calendar integrals and inventory-date experiments for S. See _season_text.READING."""

from functools import lru_cache
import math
import numpy as np
import ruin_theory as rt
from ._comparisons import Grid
from ._portfolio import integer
from ._season_text import VIEWS

CASES = {k: c for views in VIEWS.values() for k, c in views.items()}
MIX = np.array([0.75, 0.25])
LOSSES = ({(0,): 0.9, (3,): 0.1}, {(0,): 0.4, (3,): 0.6})
SERIES = {
    "elapsed": ("Cumulative ruin", ("Early", "Flat", "Late")),
    "phase": ("Ruin over the next year", ("Calendar A", "Flat", "Calendar B")),
    "marks": ("Annual ruin by large-bill timing", ("Selected", "Fixed mark law", "Fully flat")),
    "align": ("Annual ruin by alignment", ("Aligned", "Time averages", "Opposed")),
    "start": ("Ruin by initial state", ("Normal", "Stationary mix", "Adverse")),
    "zoom": ("Mixture ruin", ("Selected persistence", "Independent redraws")),
    "selection": (
        "Adverse state after review",
        ("Joint survival", "Among survivors", "All policies"),
    ),
}


def _value(key, value):
    _, lo, hi, step, _ = CASES[key].slider
    v = integer(value, key, lo, hi)
    if (v - lo) % step:
        raise ValueError("Choose a point on the grid.")
    return v


def crossing(intensities):
    """Strict continuous ruin with funds 2t. Check just before 1/2 and 1."""
    return rt.finite_time_ruin_discrete_nonhomogeneous_inventory(
        intensities, inventory_times=[0.5, 1.0], retained_counts=[1, 2]
    )


def phase_mass(month):
    """Six monthly exposures starting in the given month, wrapping at December."""
    j = _value("phase", month)
    rates = np.roll(np.repeat([1.6, 0.4], 6), 1 - j)
    return rt.periodic_pressure_weights(rates, durations=np.full(12, 1 / 12))[:6].sum()


def cumulative(t, q):
    """Calendar with integrated first-half intensity q and annual intensity 1."""
    early = 2 * q * min(t, 0.5)
    late = 2 * (1 - q) * max(t - 0.5, 0)
    return -math.expm1(-early - late + math.log1p(late))


def split_marks(percent):
    """Preserve both annual mark intensities and half-year totals."""
    x = _value("marks", percent) / 100
    return np.array([[0, 0.6 - 0.3 * x, 0.3 * x], [0, 0.1 + 0.3 * x, 0.3 * (1 - x)]])


def waves(amplitude):
    """Analytic integrals for cos(4πt) over the two half-years, signed alignment."""
    if not math.isfinite(amplitude) or abs(amplitude) > 1:
        raise ValueError("Use a signed amplitude in [-1, 1].")
    return np.tile([0, 0.35 - 0.05 * amplitude, 0.15 + 0.05 * amplitude], (2, 1))


def transition(percent):
    """Retain the state or redraw from MIX. The endpoints are iid and frozen."""
    rho = _value("start", percent) / 100
    return rho * np.eye(2) + (1 - rho) * np.tile(MIX, (2, 1))


@lru_cache(maxsize=63)
def regime(percent, initial):
    """Fixed-support recursion over 12 reviews. Reuse earlier horizons in the UI."""
    pi = {"normal": [1.0, 0.0], "mix": MIX, "adverse": [0.0, 1.0]}[initial]
    return rt.finite_time_markov_modulated_ruin(
        LOSSES,
        rt.MarkovEnvironment(pi, transition(percent)),
        initial_capitals=[1],
        premiums=[1],
        horizon=12,
    )


def row(key, value, review=8):
    v = _value(key, value)
    if key == "elapsed":
        return tuple(cumulative(v / 12, q) for q in (0.8, 0.5, 0.2))
    if key == "phase":
        mass = phase_mass(v)
        return tuple(crossing([[0, q], [0, 1 - q]]) for q in (mass, 0.5, 1 - mass))
    if key == "marks":
        return crossing(split_marks(v)), crossing(split_marks(60)), crossing(waves(0))
    if key == "align":
        return tuple(crossing(waves(a)) for a in (v / 100, 0, -v / 100))
    h = integer(review, "review", 1, 12)
    if key == "start":
        return tuple(
            regime(v, start).ruin_probabilities[h] for start in ("normal", "mix", "adverse")
        )
    if key == "zoom":
        return tuple(regime(percent, "mix").ruin_probabilities[h] for percent in (v, 0))
    mass = regime(v, "mix").survival_by_state[h]
    return mass[1], mass[1] / mass.sum(), MIX[1]


def target(key, value):
    v = _value(key, value)
    if key == "elapsed":
        return (cumulative(1, 0.8) - cumulative(v / 12, 0.8)) / (1 - cumulative(v / 12, 0.8))
    if key == "phase":
        return 1 - (2 - phase_mass(v)) / 2.5
    if key == "marks":
        return 1 - split_marks(v)[1, 1]
    if key == "align":
        return -math.exp(-0.5) * math.expm1(-waves(v / 100)[1, 2])
    raise ValueError("The seminar has no graded targets.")


@lru_cache(maxsize=40)
def grid(key, review=8):
    axis, lo, hi, step, _ = CASES[key].slider
    x = np.arange(lo, hi + 1, step)
    title, labels = SERIES[key]
    if key in VIEWS["S05"]:
        title += f" · {review} reviews" if review != 1 else " · 1 review"
    return Grid(
        title,
        axis,
        "Probability",
        x,
        labels,
        np.array([row(key, v, review) for v in x]).T,
        kind="dots" if key == "phase" else "line",
    )
