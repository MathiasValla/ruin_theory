"""Cross-check the alternative-model accounts with independent reference calculations."""

import json
from pathlib import Path
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import binom, gamma, poisson

import ruin_theory as rt
from ruin_theory.lessons import _arrivals as a
from ruin_theory.lessons._arrival_text import (
    ARRIVALS,
    DEFENCE,
    LEVEL,
    NAMES,
    PRACTICALS,
    UNIT,
    VIEWS,
)
from ruin_theory.lessons._foundations import linked_unit, location
from ruin_theory.lessons.__main__ import PORTS


def test_reading_order():
    assert list(LEVEL.values()) == ["M1"] + ["M2"] * 7 + ["PhD"] * 2
    assert list(UNIT)[4:7] == ["A05", "V02", "A06"]
    assert list(VIEWS) == list(ARRIVALS)
    assert set(ARRIVALS) | {k for group in PRACTICALS.values() for k in group} == set(UNIT)
    assert len(set(PORTS.values())) == len(PORTS)
    assert set(DEFENCE) == set(a.CASES)
    pytest.importorskip("shiny")
    assert [r.path for r in linked_unit(ARRIVALS).routes] == ["/"] + [
        "/" + k.lower() for k in ARRIVALS
    ]


@pytest.mark.parametrize("key", UNIT)
def test_notebook(key):
    path = Path(__file__).parents[1] / "notebooks/validation" / f"{key.lower()}_{NAMES[key]}.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    assert not any(c.get("outputs") for c in cells)
    body = "\n".join("".join(c["source"]) for c in cells)
    for token in [
        UNIT[key][0],
        LEVEL[key],
        "## Exercises",
        "## Worked solutions",
        "**Reading.**",
        "AI assistance",
    ]:
        assert token in body
    for part in body.split("## Exercises")[1].split("## Worked solutions"):
        assert all(f"\n{i}. " in part for i in range(1, 6))
    if key in ARRIVALS:
        assert location(key).is_file()
        for case in VIEWS[key].values():
            assert case.task in body


@pytest.mark.parametrize("key", a.CASES)
def test_grid_and_grade(key):
    g = a.grid(key)
    _, lo, hi, step, start = a.CASES[key].slider
    assert g.values.shape == (2, len(g.x))
    assert np.all((0 <= g.values) & (g.values <= 1))
    assert start in g.x and lo < start < hi
    for v in g.x:
        assert 0 <= a.target(key, int(v)) <= 1
    for v in [True, lo - 1, float("nan"), hi + 1, 1.3] + ([lo + 1] if step > 1 else []):
        with pytest.raises(ValueError):
            a.target(key, v)


@pytest.mark.parametrize("key", ["quiet", "fatal", "stage", "layer", "first", "median"])
def test_claim_cases(key):
    g = a.grid(key)
    for v, (prob, benchmark) in zip(g.x, g.values.T, strict=True):
        if key == "quiet":
            s = lambda t: gamma.sf(t, 2, scale=0.5)
            t = v / 12
            assert np.allclose([prob, benchmark], [1 - s(t + 0.5) / s(t), 1 - math.exp(-0.5)])
            expected = 1 - s(t + 0.5) / s(t + 0.25)
        elif key == "fatal":
            f = lambda x: poisson.sf(1, 2 * x)
            assert prob == pytest.approx(f(2 - v / 1000))
            expected = prob / f(2)
        elif key in ("stage", "layer"):
            p, x = (v / 100, 1) if key == "stage" else (0.5, v / 1000)
            r = 1 + p

            def survival(t):
                return (1 - p) * math.exp(-r * t) + p * math.exp(-r * t) * (1 + r * t)

            assert prob == pytest.approx(survival(x))
            expected = (
                1 - math.exp(-r * x) / prob
                if key == "stage"
                else quad(survival, x, np.inf)[0] / prob
            )
        else:
            t = v / 12
            rank = int(key == "median")
            assert np.allclose([prob, benchmark], binom.sf(rank, 3, [t * t, t]))
            expected = binom.pmf(1, 3, t * t) / prob if rank == 0 else prob / (prob + benchmark)
        assert a.target(key, int(v)) == pytest.approx(expected)


@pytest.mark.parametrize("key", ["goal", "restart"])
def test_exit_by_first_step(key):
    # The first long gap wins. Otherwise integrate over affordable bills.
    for v, (win, _) in zip(a.grid(key).x, a.grid(key).values.T, strict=True):
        u, b = (1, v / 1000) if key == "goal" else (v / 1000, 3)
        t = (b - u) / 1.25

        def cont(s):
            x = u + 1.25 * s
            return (
                math.exp(-s)
                * quad(
                    lambda y: (
                        math.exp(-y)
                        * (1 - 0.8 * math.exp(-0.2 * (x - y)))
                        / (1 - 0.8 * math.exp(-0.2 * b))
                    ),
                    0,
                    x,
                )[0]
            )

        assert win == pytest.approx(math.exp(-t) + quad(cont, 0, t)[0])
        expected = (
            (win - math.exp(-t)) / win
            if key == "goal"
            else 1 - (1 - win) / (0.8 * math.exp(-0.2 * u))
        )
        assert a.target(key, int(v)) == pytest.approx(expected)


@pytest.mark.parametrize("months", [13, 24, 36, 48])
def test_dual_series(months):
    t = months / 12

    def density(s):
        n = np.arange(1, 51)
        return poisson.pmf(n, 1.5 * s) @ poisson.pmf(n - 1, s - 1) / s

    later = quad(density, 1, t)[0]
    assert a.target("later", months) == pytest.approx(later / poisson.sf(0, 1.5), abs=1e-10)
    assert a.target("runway", 1000) == pytest.approx(poisson.pmf(1, 1.5) / poisson.sf(0, 1.5))


@pytest.mark.parametrize("v", range(1, 21))
def test_first_failure_independent_killed_chain(v):
    from scipy.linalg import expm

    r = v / 10
    # Ignore states above 24. Reaching them requires at least 25 injections.
    assert poisson.sf(24, r) < 1e-15
    q = np.diag(np.full(25, -1 - r)) + np.diag(np.ones(24), -1) + np.diag(np.full(24, r), 1)
    failure = 1 - expm(q)[0].sum()
    assert a.grid("race").values[0, v - 1] == pytest.approx(failure, abs=1e-13)
    three = quad(lambda t: r * t * t * math.exp(-(1 + r) * t) / 2, 0, 1)[0]
    assert a.target("race", v) == pytest.approx(three / failure)


def test_claim_clock_does_not_restart():
    for v, (claim, _) in zip(a.grid("memory").x, a.grid("memory").values.T, strict=True):
        x = v / 12
        z = quad(lambda t: 4 * (x + t) * math.exp(-3 * t) / (1 + 2 * x), 0, np.inf)[0]
        assert claim == pytest.approx(z)
        assert a.target("memory", int(v)) == pytest.approx(4 * x / (3 * (1 + 2 * x) * z))


def test_deadline_tie_and_paired_counts():
    clock = rt.poisson_ospp(1.5)
    value = rt.ordered_two_sided_survival(
        clock, rt.deterministic(1), rt.PremiumBoundary.linear(1), 0.6, 2.6, 2, max_claims=0
    )
    assert value == pytest.approx(math.exp(-3))
    wait = rt.phase_type([1, 0], [[-2, 2], [0, -2]])
    for m in (1, 4, 10):
        counts = rt.phase_type_renewal_count_pmf(wait, 3, max_count=m)
        assert counts.tail_probability == pytest.approx(poisson.sf(2 * m + 1, 6))
