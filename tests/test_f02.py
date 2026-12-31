"""Validate the F02 clock, exposure convention, seeded simulations and notebook."""

import json
from math import exp, factorial, sqrt
from pathlib import Path

import numpy as np
import pytest

from apps.f02.counts import REPEATS, TAIL, annual_counts, choices, experiment


def test_right_endpoint_is_included_and_empty_window_is_allowed():
    t = np.array([0.3, 1, np.nextafter(1.0, 2.0), 3.0, 5.0])
    np.testing.assert_array_equal(annual_counts(t), [2, 1, 1, 0, 1])
    assert not annual_counts([]).any()
    quiet = experiment(0.5, 120)
    assert quiet.times.size == quiet.gaps.size == quiet.counts.sum() == 0


def test_student_record():
    record = experiment(2.0, 113)
    np.testing.assert_array_equal(record.counts, [3, 0, 4, 1, 3])
    assert record.gaps[3] == pytest.approx(1.97750356, abs=1e-8)
    np.testing.assert_allclose(np.cumsum(record.gaps), record.times)
    assert (record.repeated == 0).sum() == 1393
    assert record.repeated.mean() == pytest.approx(1.9906)
    assert choices(2)["none"] == "13.5%"


@pytest.mark.parametrize("rate", np.arange(0.5, 5.1, 0.5))
def test_count_law_and_coupling(rate):
    r = experiment(rate, 113)
    # The same unit exponential variables yield the same standardized arrival times.
    fast = experiment(5.0, 113)
    np.testing.assert_allclose(rate * r.times, 5.0 * fast.times[: len(r.times)])
    assert r.counts.sum() == len(r.times)
    assert len(set(choices(rate).values())) == 4

    observed, theory = r.histogram()
    assert observed.sum() == REPEATS
    assert observed[-1] == (r.repeated >= TAIL).sum()
    assert theory.sum() == pytest.approx(1.0)
    for k in range(TAIL):
        assert theory[k] == pytest.approx(exp(-rate) * rate**k / factorial(k))
    # Six standard errors allow for Monte Carlo uncertainty at every rate.
    assert abs(r.repeated.mean() - rate) < 6 * sqrt(rate / REPEATS)
    assert abs(observed[0] / REPEATS - r.p_zero) < 6 * sqrt(r.p_zero * (1 - r.p_zero) / REPEATS)


def test_notebook_replays_both_streams():
    notebook = (
        Path(__file__).resolve().parents[1] / "notebooks/validation/f02_counting_claims.ipynb"
    )
    scope = {}
    for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), notebook.name, "exec"), scope)
        if "many_years" in scope:
            break
    for rate, seed in [(2.0, 113), (0.5, 120), (5.0, 114)]:
        r = experiment(rate, seed)
        np.testing.assert_allclose(scope["arrivals"](rate, seed), r.times)
        np.testing.assert_array_equal(scope["many_years"](rate, seed), r.repeated)


@pytest.mark.parametrize(
    "rate,seed",
    [
        (0, 2),
        (np.inf, 0),
        (np.nan, 1),
        (6, 3),
        (2, -1),
        (True, 10),
        ("2", 12),
        (1, False),
        (3, 1.5),
    ],
)
def test_bad_inputs(rate, seed):
    with pytest.raises(ValueError):
        experiment(rate, seed)
