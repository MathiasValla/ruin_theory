"""Pathwise checks for F05. These run without Shiny or a notebook kernel."""

from dataclasses import replace
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from apps.f01.reserve import reserve_path
from apps.f05.paired_chart import paired_chart
from ruin_theory import SimulationPath
from ruin_theory.lessons._walk import draw_path, embed


@pytest.mark.parametrize("opening", range(0, 4001, 250))
def test_exact_history_and_strict_threshold(opening):
    path = reserve_path(opening)
    w = embed(path)
    np.testing.assert_array_equal(w.waits, [1, 1, 2])
    np.testing.assert_array_equal(w.earned, [1000, 1000, 2000])
    np.testing.assert_array_equal(w.increments, [2000, 1000, -1500])
    np.testing.assert_array_equal(w.levels, [0, 2000, 3000, 1500])
    assert w.first == (1 if opening < 2000 else 2 if opening < 3000 else None)
    assert w.peak == 3000
    assert path.minimum_reserve == opening - w.peak
    assert path.ruin_time == w.ruin_time


@pytest.mark.parametrize(
    "payment,expected",
    [
        (0.0, None),
        (np.nextafter(5000.0, 0.0), None),
        (5000.0, None),
        (np.nextafter(5000.0, np.inf), 1),
        (5001.0, 1),
    ],
)
def test_deadline_and_one_float_either_side_of_equality(payment, expected):
    # The only claim occurs at the inclusive right endpoint. Do not use
    # rounded displays or an isclose tolerance to classify a strict crossing.
    path = SimulationPath(
        times=np.array([0, 5, 5]),
        reserves=np.array([0, 5000, 5000 - payment]),
        claim_times=np.array([5]),
        claim_sizes=np.array([payment]),
        initial_capital=0,
        premium_rate=1000,
        horizon=5,
        ruin_time=5 if expected else None,
    )
    w = embed(path)
    assert w.first == expected
    assert w.ruin_time == path.ruin_time
    assert w.peak == max(0, payment - 5000)
    no_income = replace(
        path, reserves=np.array([0, 0, -payment]), premium_rate=0, ruin_time=5 if payment else None
    )
    assert embed(no_income).peak == payment
    assert embed(no_income).ruin_time == no_income.ruin_time


def test_replay_simulation_on_both_clocks():
    first = embed(draw_path())
    assert first.first == 2
    assert first.peak == pytest.approx(2270.872261258689)
    assert first.ruin_time == pytest.approx(0.9560172193455908)
    for u, index in [(2250, 4), (2500, None)]:
        w = embed(draw_path(105, u))
        np.testing.assert_array_equal(w.levels, first.levels)
        np.testing.assert_array_equal(w.path.claim_times, first.path.claim_times)
        assert w.first == index
        if index:
            assert w.ruin_time == w.path.claim_times[index - 1]
    # At seed 106 every post-claim loss is negative. The peak is the opening.
    below = embed(draw_path(106, 0))
    assert len(below.waits) == 2 and max(below.levels[1:]) < 0
    assert below.peak == 0 and below.first is None
    empty = embed(draw_path(122, 0))
    assert empty.peak == 0 and empty.ruin_time is None
    assert empty.levels.tolist() == [0] and not len(empty.waits)


def test_same_steps_different_dates():
    w = embed(reserve_path(2000))
    other = SimulationPath(
        times=np.array([0, 1, 1, 3, 3, 4.75, 4.75, 5]),
        reserves=np.array([2000, 3000, 0, 2000, -1000, 750, 500, 750]),
        claim_times=np.array([1, 3, 4.75]),
        claim_sizes=np.array([3000, 3000, 250]),
        initial_capital=2000,
        premium_rate=1000,
        horizon=5,
        ruin_time=3,
    )
    v = embed(other)
    np.testing.assert_array_equal(v.levels, w.levels)
    assert v.first == w.first == 2
    assert v.ruin_time == 3 and w.ruin_time == 2


def test_walk_agrees_with_reserve_simulator_and_notebook():
    # Notebook definitions are independent of the Shiny application.
    notebook = (
        Path(__file__).resolve().parents[1] / "notebooks/validation/f05_embedded_loss_walk.ipynb"
    )
    scope = {}
    for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
        code = "".join(cell["source"])
        if cell["cell_type"] == "code" and "def loss_walk(" in code:
            exec(compile(code, notebook.name, "exec"), scope)
    for seed in range(250):
        p = draw_path(seed, (seed % 17) * 250)
        w = embed(p)
        n = len(p.claim_sizes)
        _, steps, levels = scope["loss_walk"](p.claim_times, p.claim_sizes, p.premium_rate)
        np.testing.assert_array_equal(w.increments, steps)
        np.testing.assert_array_equal(w.levels, levels)
        np.testing.assert_allclose(
            w.levels[1:],
            np.cumsum(p.claim_sizes) - p.premium_rate * p.claim_times,
            atol=1e-9,
            rtol=0,
        )
        np.testing.assert_allclose(
            p.initial_capital - w.levels[1:], p.reserves[2 : 2 * n + 1 : 2], atol=1e-9, rtol=0
        )
        assert abs(p.minimum_reserve - (p.initial_capital - w.peak)) < 1e-9
        assert p.ruin_time == w.ruin_time
        assert p.ruined == (w.first is not None)


@pytest.mark.parametrize("compact", [False, True])
def test_linked_charts_have_one_target_per_claim_and_two_equal_scales(compact):
    for p, index in [
        (reserve_path(2000), 3),
        (reserve_path(3000), None),
        (draw_path(), None),
        (draw_path(122), None),
        (draw_path(111), None),
    ]:
        w = embed(p)
        svg = ElementTree.fromstring(paired_chart(w, index, compact=compact))
        assert svg.get("aria-label")
        targets = svg.findall(".//{*}g[@tabindex='0']")
        assert len(targets) == len(w.waits)
        thresholds = svg.findall(".//{*}line[@class='threshold']")
        assert len(thresholds) == 2
        offset = float(thresholds[1].get("y1")) - float(thresholds[0].get("y1"))
        for k, target in enumerate(targets, 1):
            assert f"Claim {k}," in target.get("aria-label")
            calendar, walk = target.findall("./{*}circle[@class='hit']")
            assert float(walk.get("cy")) - float(calendar.get("cy")) == pytest.approx(offset)
        rings = svg.findall(".//{*}circle[@class='ring']")
        assert len(rings) == (2 if index or w.first else 0)


@pytest.mark.parametrize(
    "change",
    [
        {"premium_rate": -1},
        {"initial_capital": -1},
        {"premium_rate": np.nan},
        {"times": [0, 1, 1, 2, 2]},
        {"horizon": np.inf},
        {"injection_times": [1]},
        {"injection_sizes": [100]},
        {"claim_times": [1, 1, 2]},
        {"claim_times": [0, 1, 3]},
        {"claim_times": [1, 3, 6]},
        {"claim_times": [1, np.nan, 4]},
        {"claim_times": [2, 1, 4]},
        {"claim_sizes": [1, -2, 4]},
        {"claim_sizes": [1, 2]},
        {"claim_sizes": [1, 2, np.inf]},
        {"claim_times": [[1, 2, 4]], "claim_sizes": [[1, 2, 3]]},
    ],
)
def test_reject_incomplete_or_incompatible_paths(change):
    with pytest.raises(ValueError):
        embed(replace(reserve_path(2000), **change))


@pytest.mark.parametrize("bad", [True, -1, 0.1, "123", None, np.inf, np.nan])
def test_invalid_seed_or_capital(bad):
    with pytest.raises(ValueError):
        draw_path(seed=bad)
    with pytest.raises(ValueError):
        draw_path(capital=bad)
