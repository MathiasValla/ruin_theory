"""Independent event, allocation and first-exit checks for G01–G05."""

from itertools import product
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import poisson

from ruin_theory.lessons import _group_cases as g
from ruin_theory.lessons.__main__ import PORTS
from ruin_theory.lessons._foundations import ACTIVE, linked_unit, location
from ruin_theory.lessons._group_text import LEVEL, UNIT, GROUPS, PRACTICALS, VIEWS, NAMES


def cells(key):
    name = f"{key.lower()}_{NAMES[key]}.ipynb"
    if key in GROUPS:
        assert name in location(key).read_text(encoding="utf-8")
    return json.loads(
        (Path(__file__).parents[1] / "notebooks/validation" / name).read_text(encoding="utf-8")
    )["cells"]


def test_group_navigation():
    assert list(LEVEL.values()) == ["M2", "M2", "PhD", "PhD", "Researcher"]
    assert list(GROUPS) == list(VIEWS) == ["G01", "G02", "G03"]
    assert PRACTICALS == {"G03": ("G04", "G05")}
    assert len(set(PORTS.values())) == len(PORTS)
    pytest.importorskip("shiny")
    assert [r.path for r in linked_unit(GROUPS).routes] == ["/", "/g01", "/g02", "/g03"]
    assert not ACTIVE.get()


@pytest.mark.parametrize("key", UNIT)
def test_group_student_notebook(key):
    book = cells(key)
    assert not any(c.get("outputs") for c in book)
    body = "\n".join("".join(c["source"]) for c in book)
    for token in [UNIT[key][0], LEVEL[key], "Source notes", "AI assistance"]:
        assert token in body
    if LEVEL[key] != "M2":
        assert "directions" in body.lower()
        for word in ("exercise", "quiz", "worked solution", "multiple choice"):
            assert word not in body.lower()
        for view in VIEWS.get(key, {}).values():
            assert view.direction and not hasattr(view, "task")
    else:
        for case in VIEWS[key].values():
            assert case.task in body
        for part in body.split("## Exercises")[1].split("## Worked solutions"):
            assert all(f"\n{i}. " in part for i in range(1, 6))


@pytest.mark.parametrize("a,b,n", [(1, 1, 5), *[(x, 4 - x, 4) for x in range(5)]])
def test_unstopped_histories(a, b, n):
    mass = np.zeros(6)
    for events in product((0, 1), repeat=2 * n):
        lines = np.asarray(events).reshape(n, 2)
        reserve = np.array([a, b]) + np.cumsum(1 - 3 * lines, axis=0)
        fail = reserve < 0
        p = 0.3 ** sum(events) * 0.7 ** (2 * n - sum(events))
        mass += p * np.array(
            [
                fail.any(),
                (reserve.sum(axis=1) < 0).any(),
                fail.all(axis=1).any(),
                fail.any(axis=0).all(),
                not fail[-1].any(),
                fail.any() and not fail[-1].any(),
            ]
        )
    np.testing.assert_allclose(g.paths(a, b)[:, n], mass[:3], atol=1e-14)
    if n == 5:
        assert g.target("dates", n) == pytest.approx(mass[3] / mass[0])
        assert mass[3] - mass[2] == pytest.approx(0.03111696)
    else:
        assert g.target("split", a) == pytest.approx(mass[5] / mass[4])


def test_common_shock_direct_count_sum():
    i, j, k = np.indices((17, 17, 17))
    A, B = i + k > 1, j + k > 2
    for v in range(0, 101, 5):
        q = v / 100
        p = poisson.pmf(i, 1 - q) * poisson.pmf(j, 1 - q) * poisson.pmf(k, q)
        brute = [p[mask].sum() for mask in (A | B, i + j + 2 * k > 3, A & B)]
        np.testing.assert_allclose(g.exact(q), brute, atol=1e-13)
        assert g.target("share", v) == pytest.approx(p[~A & ~B & (k == 1)].sum() / p[~A & ~B].sum())
        assert p[A].sum() == pytest.approx(poisson.sf(1, 1))
        assert p[B].sum() == pytest.approx(poisson.sf(2, 1))


def test_truncation_and_sign():
    indep = g.exact(0)[1]
    for k in range(1, 10):
        cap = g.truncated(k)
        risk = cap.ruin_probabilities[-1]
        loss = g.target("cutoff", k)
        assert loss == pytest.approx(1 - math.prod(poisson.cdf(k, v) for v in (0.4, 0.4, 0.6)))
        assert abs(risk - g.exact(0.6)[1]) <= loss + 1e-14
        assert loss <= cap.truncation_error_bound + 1e-14
        assert (risk - loss > indep) == (k >= 3)


def test_allocations_and_printed_values():
    for idx, printed in [(50, 3.543410871), (30, 6.976665007), (8, 10)]:
        assert g.optimum(idx, weighted=True) == pytest.approx(printed, abs=1e-9)
        assert (g.optimum(idx) == printed) == (idx == 8)
    for idx in range(8, 61, 2):
        x = g.optimum(idx)
        eps = 1e-5
        choices = [max(x - eps, 0), x, min(10, x + eps)]
        area, times, risk = g.account(choices, idx)
        J = area.sum(axis=0)
        slope = times[1, 1] - times[0, 1]
        assert J[1] <= min(J) + 1e-11
        if x == 10:
            assert slope <= 0
        else:
            assert abs(slope) < 1e-10
            assert np.isclose(risk[0, 1], risk[1, 1]) == (idx == 40)
        assert (J[-1] - J[0]) / (choices[-1] - choices[0]) == pytest.approx(slope, abs=1e-4)
        assert g.grid("area", idx).values[0].min() >= J[1] - 1e-10


@pytest.mark.parametrize("mode", g.CASES)
def test_export_on_grid(mode):
    chart = g.grid(mode)
    assert chart.values.shape == (len(chart.labels), len(chart.x))
    assert np.all(np.isfinite(chart.values)) and np.all(chart.values >= 0)
    if mode in VIEWS["G03"]:
        with pytest.raises(ValueError):
            g.target(mode, chart.x[0])
    else:
        assert all(0 <= g.target(mode, v) <= 1 for v in chart.x)


def test_input_limits():
    for function, arg in [
        (g.parameter, 9),
        (g.parameter, 7),
        (g.parameter, 62),
        (g.paths, True),
        (g.exact, np.nan),
        (g.exact, 1.01),
        (g.truncated, 0),
        (g.truncated, 10),
    ]:
        with pytest.raises(ValueError):
            function(arg)
    with pytest.raises(ValueError):
        g.target("share", 11)
    with pytest.raises(ValueError):
        g.account(-0.01, 30)


def test_group_notebook_first_exit():
    # Execute the actual small dense reference cells. No second implementation in the app.
    pytest.importorskip("matplotlib")
    ctx = {}
    for cell in cells("G05"):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            exec(compile(source, "G05-" + cell["id"], "exec"), ctx)
            if "def envelope(" in source:
                break
    bounds = ctx["envelope"]
    with pytest.raises(ValueError):
        bounds(1, -1)
    np.testing.assert_allclose(bounds(1, 0), [0, 0, 3.6])
    ref = ctx["chain"](64).expected_penalties[0]
    for L, T in [(2, 4), (4, 4), (4, 24), (16, 24), (32, 48)]:
        j, s, t = bounds(L, T)
        assert j <= ref <= j + s + t
        assert 0 <= t <= 3.6 * math.exp(-T / 4) + 1e-12
        assert s >= 0
    assert (s + t) / 2 < 0.001
    assert ctx["chain"](4, ruin=(0, 1)).expected_penalties.sum() == 0
