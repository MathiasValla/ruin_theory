"""Independent calendar, exposure, generator and regime checks for unit S."""

from itertools import product
import json
import math
from pathlib import Path

import numpy as np
import pytest
import ruin_theory as rt
from ruin_theory.lessons import _season_cases as s
from ruin_theory.lessons.__main__ import PORTS
from ruin_theory.lessons._foundations import ACTIVE, linked_unit, location
from ruin_theory.lessons._season_text import LEVEL, UNIT, SEASONS, PRACTICALS, VIEWS, NAMES


def test_seasons_navigation():
    assert list(LEVEL.values()) == ["M2"] * 4 + ["PhD"]
    assert list(SEASONS) == list(VIEWS) == ["S01", "S02", "S05"]
    assert PRACTICALS == {"S02": ("S03", "S04")}
    assert len(set(PORTS.values())) == len(PORTS)
    pytest.importorskip("shiny")
    assert [r.path for r in linked_unit(SEASONS).routes] == ["/", "/s01", "/s02", "/s05"]
    assert not ACTIVE.get()


@pytest.mark.parametrize("key", UNIT)
def test_student_notebook(key):
    folder = Path(__file__).parents[1] / "notebooks/validation"
    name = f"{key.lower()}_{NAMES[key]}.ipynb"
    if key in SEASONS:
        assert name in location(key).read_text(encoding="utf-8")
    cells = json.loads((folder / name).read_text(encoding="utf-8"))["cells"]
    assert not any(c.get("outputs") for c in cells)
    body = "\n".join("".join(c["source"]) for c in cells)
    for token in [UNIT[key][0], LEVEL[key], "Source notes", "AI assistance"]:
        assert token in body
    if key == "S05":
        assert "Research directions" in body
        for word in ("exercise", "quiz", "worked solution", "multiple choice"):
            assert word not in body.lower()
        for view in VIEWS[key].values():
            assert view.direction and not hasattr(view, "task")
    else:
        for case in VIEWS.get(key, {}).values():
            assert case.task in body
        for part in body.split("## Exercises")[1].split("## Worked solutions"):
            assert all(f"\n{i}. " in part for i in range(1, 6))


@pytest.mark.parametrize("mode", s.CASES)
def test_grids(mode):
    _, lo, hi, step, start = s.CASES[mode].slider
    g = s.grid(mode)
    np.testing.assert_array_equal(g.x, np.arange(lo, hi + 1, step))
    assert start in g.x
    assert np.all((g.values >= 0) & (g.values <= 1))
    assert g.values.shape == (len(g.labels), len(g.x))
    assert len(g.columns()) == len(g.labels) + 1
    for v in (lo - 1, hi + 1, False, 1.3):
        with pytest.raises(ValueError):
            s.row(mode, v)
    if step > 1:
        with pytest.raises(ValueError):
            s.row(mode, lo + 1)


def test_periodic_exposure_and_passage():
    curve = s.grid("elapsed")
    assert np.all(np.diff(curve.values, axis=1) >= 0)
    np.testing.assert_allclose(curve.values[:, 0], 0)
    np.testing.assert_allclose(curve.values[:, -1], 1 - np.array([1.2, 1.5, 1.8]) / math.e)
    for h in range(13):
        t = h / 12
        z = min(1.6 * t, 0.8) + 0.4 * max(t - 0.5, 0)
        survived = math.exp(-z) * (1 + 0.4 * max(t - 0.5, 0))
        assert s.target("elapsed", h) == pytest.approx(1 - 1.2 / math.e / survived)
    risk = s.grid("phase").values
    np.testing.assert_allclose(np.roll(risk[0], 6), risk[2])
    np.testing.assert_allclose(risk[0].mean(), risk[1, 0])
    for m in range(1, 13):
        q = 0.8 - 0.1 * min(m - 1, 13 - m)
        assert s.phase_mass(m) == pytest.approx(q)
        assert s.target("phase", m) == pytest.approx((0.5 + q) / 2.5)


def test_annual_mark_law_and_interaction():
    for v in range(0, 101, 5):
        M = s.split_marks(v)
        np.testing.assert_allclose(M.sum(axis=0), [0, 0.7, 0.3])
        np.testing.assert_allclose(M.sum(axis=1), [0.6, 0.4])
        assert s.row("marks", v)[0] == pytest.approx(1 - (1.1 + 0.003 * v) / math.e)
        assert s.target("marks", v) == pytest.approx(0.9 - 0.003 * v)
        assert s.target("align", v) == pytest.approx(math.exp(-0.5) - math.exp(-0.65 - 0.0005 * v))
        assert s.row("align", v)[0] - s.row("align", v)[2] == pytest.approx(v * 0.001 / math.e)
    for a in [-1, 0, 0.6, 1]:

        def w(t):
            return math.cos(4 * math.pi * t)

        M = rt.claim_size_intensities_from_functions(
            lambda t: 1 + abs(a) * w(t),
            lambda t: [0, 0.7 - 0.2 * np.sign(a) * w(t), 0.3 + 0.2 * np.sign(a) * w(t)],
            [0.5, 1],
            max_claim_size=2,
        )
        np.testing.assert_allclose(M, s.waves(a), atol=1e-12)
    with pytest.raises(ValueError):
        s.waves(1.1)


def test_silent_exposure_and_cap():
    amounts = np.zeros(720)
    amounts[0:2] = [3000, 9000]
    fit = rt.calibrate_storm_loss_days(
        amounts,
        np.tile(np.repeat(np.arange(1, 13), 30), 2),
        np.repeat([1, 2], 360),
        retained_loss_cap=5000,
        monetary_unit=1000,
    )
    assert fit.n_years == 2 and fit.frequencies[0] == 12
    assert fit.distributions[0].mean() == 4
    np.testing.assert_allclose(fit.loss_weights, [4] + [0] * 11)


def test_switches_and_generator():
    q = np.array([[-0.4, 0.4], [1.2, -1.2]])
    for dt in [0.5, 1]:
        T = rt.transition_matrix_from_generator(q, step=dt)
        np.testing.assert_allclose(
            T, np.tile(s.MIX, (2, 1)) + np.exp(-1.6 * dt) * (np.eye(2) - s.MIX)
        )
        np.testing.assert_allclose(T @ T, rt.transition_matrix_from_generator(q, step=2 * dt))
        assert T[1, 1] > math.exp(-1.2 * dt)


@pytest.mark.parametrize("v", [0, 45, 70, 100])
def test_joint_path_enumeration(v):
    P = s.transition(v)
    np.testing.assert_allclose(s.MIX @ P, s.MIX)
    # Sum all state histories including the next state and all bill patterns.
    b = [0.1, 0.6]
    joint = np.zeros(2)
    for states in product(range(2), repeat=5):
        path = s.MIX[states[0]] * math.prod(P[i, j] for i, j in zip(states, states[1:]))
        for bills in product((0, 1), repeat=4):
            if all(3 * sum(bills[:t]) <= 1 + t for t in range(1, 5)):
                joint[states[4]] += path * math.prod(
                    b[i] if z else 1 - b[i] for i, z in zip(states[:4], bills, strict=True)
                )
    np.testing.assert_allclose(s.regime(v, "mix").survival_by_state[4], joint)
    np.testing.assert_allclose(s.row("selection", v, 4), [joint[1], joint[1] / joint.sum(), 0.25])


def test_horizon_and_interior_maximum():
    for h in range(1, 13):
        a, b, c = s.grid("start", h).values
        np.testing.assert_allclose(b, 0.75 * a + 0.25 * c, atol=1e-14)
        z = s.grid("zoom", h)
        np.testing.assert_allclose(z.values[0], b)
        np.testing.assert_allclose(z.values[1], b[0])
        if h <= 2:
            np.testing.assert_allclose(b, 0.225)
        if h == 3:
            r = z.x / 100
            np.testing.assert_allclose(
                b, 0.225 + 0.225**2 * (1 - 0.225) + 0.55 * 0.046875 * r - 0.022265625 * r * r
            )
    assert s.grid("zoom", 8).values[0].argmax() == 9
    for bad in (0, 13):
        with pytest.raises(ValueError):
            s.row("start", 10, bad)
