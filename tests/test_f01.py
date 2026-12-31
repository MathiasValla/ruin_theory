"""Checks for the fixed, unstopped history in the F01 practical. No Shiny dependency."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from apps.f01.reserve import euros, explain, reserve_path


@pytest.mark.parametrize(
    ("capital", "year"),
    [(0, 1), (1999, 1), (2000, 2), (2999, 2), (3000, None), (3001, None), (5000, None)],
)
def test_first_strict_crossing(capital, year):
    path = reserve_path(capital)
    assert path.ruin_time == year
    assert path.minimum_reserve == capital - 3000
    assert path.terminal_reserve == capital - 500
    assert path.horizon == 5
    answers = [s for s in ("1", "2", "4", "none") if explain(path, s)[0]]
    assert answers == ["none" if year is None else str(year)]


def test_both_sides_of_each_jump_and_recovery():
    path = reserve_path(2000)
    np.testing.assert_array_equal(path.times, [0, 1, 1, 2, 2, 4, 4, 5])
    np.testing.assert_array_equal(path.reserves, [2000, 3000, 0, 1000, -1000, 1000, 500, 1500])
    assert path.surplus_before_ruin == path.deficit_at_ruin == 1000
    assert path.claim_causing_ruin == 2000
    assert euros(-path.deficit_at_ruin) == "−€1,000"
    assert euros(path.terminal_reserve) == "€1,500"
    assert "Year 1 leaves €0" in explain(path, "1")[1]


@pytest.mark.parametrize("capital", [-1, 5001, 1500.2, np.inf, np.nan, True, "1000"])
def test_invalid_capital(capital):
    with pytest.raises(ValueError, match="Capital"):
        reserve_path(capital)


def test_companion_agrees_at_every_slider_position():
    # The downloadable notebook derives the path independently by cumulative sums.
    root = Path(__file__).resolve().parents[1]
    notebook = root / "notebooks" / "validation" / "f01_reserve_path.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    scope = {}
    for cell in cells:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), notebook.name, "exec"), scope)
        if "replay" in scope:
            break

    for u in range(0, 5001, 250):
        actual = reserve_path(u)
        expected = scope["replay"](u)
        assert actual.ruin_time == expected.ruin_time
        np.testing.assert_array_equal(actual.reserves, expected.reserves)
        np.testing.assert_array_equal(actual.times, expected.times)
        np.testing.assert_array_equal(actual.claim_times, expected.claim_times)
        np.testing.assert_array_equal(actual.claim_sizes, expected.claim_sizes)
        np.testing.assert_array_equal(np.diff(actual.reserves)[::2], [1000, 1000, 2000, 1000])
