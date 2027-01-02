"""Independent checks for the I01 practical and I02 seminar."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

import ruin_theory as rt
from ruin_theory.lessons import _byclaim_cases as cases
from ruin_theory.lessons.__main__ import PORTS
from ruin_theory.lessons._byclaim_text import LEVEL, UNIT, VIEWS, NAMES
from ruin_theory.lessons._foundations import ACTIVE, linked_unit, location


def test_progression():
    assert LEVEL == {"I01": "M2", "I02": "PhD"}
    assert len(set(PORTS.values())) == len(PORTS)
    pytest.importorskip("shiny")
    assert [r.path for r in linked_unit(UNIT).routes] == ["/", "/i01", "/i02"]
    assert not ACTIVE.get()


@pytest.mark.parametrize("key", UNIT)
def test_student_copy(key):
    folder = Path(__file__).parents[1] / "notebooks/validation"
    name = f"{key.lower()}_{NAMES[key]}.ipynb"
    assert name in location(key).read_text(encoding="utf-8")
    cells = json.loads((folder / name).read_text(encoding="utf-8"))["cells"]
    assert not any(c.get("outputs") for c in cells)
    body = "\n".join("".join(c["source"]) for c in cells)
    for token in [UNIT[key][0], LEVEL[key], "AI assistance", "10.3390/math14234405"]:
        assert token in body
    if key == "I01":
        for case in VIEWS[key].values():
            assert case.task in body
        for part in body.split("## Exercises")[1].split("## Worked solutions"):
            assert all(f"\n{i}. " in part for i in range(1, 6))
    else:
        assert "Research directions" in body and "2611.18704v1" in body
        for term in ("exercise", "quiz", "worked solution", "multiple choice"):
            assert term not in body.lower()
        for case in VIEWS[key].values():
            assert case.direction and not hasattr(case, "task")


@pytest.mark.parametrize("mode", cases.CASES)
def test_grids(mode):
    _, lo, hi, step, default = cases.CASES[mode].slider
    g = cases.grid(mode)
    np.testing.assert_array_equal(g.x, np.arange(lo, hi + 1, step))
    assert np.isfinite(g.values).all() and default in g.x
    assert g.values.shape == (len(g.labels), len(g.x))
    assert len(g.columns()) == len(g.labels) + 1
    for v in [lo - 1, hi + 1, 0.5, True]:
        with pytest.raises((TypeError, ValueError)):
            cases.row(mode, v)
    if step > 1:
        with pytest.raises(ValueError):
            cases.row(mode, lo + 1)


def test_activation_bayes_and_cash():
    g = cases.grid("batch")
    means = g.x / 10
    np.testing.assert_allclose(g.values[0], -0.6 * np.expm1(-means))
    np.testing.assert_allclose(g.values[1], 0.6 * means / (1 + means))
    for v, prob in zip(g.x, g.values[0], strict=True):
        assert cases.target("batch", v) * (1 - prob) == pytest.approx(0.6 - prob)
    g = cases.grid("lag")
    first, mature, due = g.values
    np.testing.assert_allclose(first + due, mature)
    np.testing.assert_allclose(mature, 9.8)
    np.testing.assert_allclose([cases.target("lag", v) for v in g.x], 2 * due)
    with pytest.raises(ValueError):
        cases.target("memory", 10)


def test_secondary_sample():
    for law, variance in [("poisson", 0.585), ("geometric", 0.9225)]:
        cost = cases.batch(1.5, law).sample_total(50_000, np.random.default_rng(108))
        assert abs(cost.mean() - 0.45) < 5 * math.sqrt(variance / cost.size)
        assert abs(np.mean(cost > 0) - cases.row("batch", 15)[int(law == "geometric")]) < 0.012


def test_persistence_and_prevention():
    for mode in ("memory", "spend"):
        for v in cases.grid(mode).x:
            p = v / 1000 if mode == "spend" else 0
            a = 0.55 * math.exp(-0.45 * p) if mode == "spend" else v / 100
            m = 10 / (1 - a)
            expected = np.array([10 + 10 * a, m + (10 - m) * a**10, m])
            np.testing.assert_allclose(
                cases.row(mode, v), expected if mode == "memory" else 17 - p - expected
            )
    assert cases.row("spend", 0)[0] > 0 > cases.row("spend", 0)[-1]


def test_two_line_covariance():
    for v in cases.grid("coupling").x:
        p = v / 100
        a = np.array([[0.41, p], [0.05, 0.30]])
        assert max(abs(np.linalg.eigvals(a))) < 1
        mean, first, tenth, limit = cases.joint_moments(p)
        np.testing.assert_allclose(mean - a @ mean, [5, 7])
        np.testing.assert_allclose(first.diagonal(), mean)
        cross = 0.41 * 0.05 * mean[0] + p * 0.30 * mean[1]
        assert first[0, 1] == pytest.approx(cross)
        # Work with excess covariance over independent Poisson coordinates.
        extra = np.zeros((2, 2))
        for t in range(1, 101):
            extra = a @ extra @ a.T + np.array([[0, cross], [cross, 0]])
            if t == 2:
                assert extra[0, 0] == pytest.approx(2 * 0.41 * p * cross)
            if t == 10:
                np.testing.assert_allclose(extra + np.diag(mean), tenth)
        np.testing.assert_allclose(extra + np.diag(mean), limit)
        np.testing.assert_allclose(cases.row("coupling", v), [cross, limit[0, 1]])
    for p in (np.nan, -0.5, 1.1):
        with pytest.raises(ValueError):
            cases.joint_moments(p)


def test_published_comparison_and_final_review():
    prob, lo, hi, last = cases.benchmark()
    assert lo < prob < hi and lo < 0.244 + 0.00111 and hi > 0.244 - 0.00111
    assert 0 < last < 0.01
    model = rt.INARByClaimModel(0, 0, 0, 0, 0, rt.deterministic(2), rt.deterministic(1))
    for inclusive in (False, True):
        path = rt.simulate_inar_byclaim_path(model, 1, seed=13, ruin_inclusive=inclusive)
        assert path.ruined == inclusive
