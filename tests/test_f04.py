"""F04. Compare convolution, independent Poisson splitting, Panjer and simulation."""

import json
from math import comb, exp, factorial, sqrt
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from apps.f04.loss_chart import aggregate_chart, fixed_chart
from apps.f04.payments import (
    INITIAL_SEED,
    LIMIT,
    PERIODS,
    SIZE,
    STEP,
    conditional,
    contributions,
    layers,
    panjer,
    simulate,
)
from ruin_theory import panjer_recursion


@pytest.mark.parametrize("n", range(LIMIT + 1))
def test_fixed_count_including_empty_sum(n):
    """Given n, an outcome with k large claims has index n + 2k."""
    masses = conditional(n)
    expected = np.zeros(3 * n + 1)
    for k in range(n + 1):
        expected[n + 2 * k] = comb(n, k) / 2**n
    np.testing.assert_array_equal(masses, expected)
    assert masses.sum() == 1


def test_mix_and_reverse_conditioning():
    pieces = layers()
    np.testing.assert_allclose(pieces.sum(axis=0), panjer(12), atol=1e-14)
    weights = [exp(-2) * 2**n / factorial(n) for n in range(4)]
    np.testing.assert_allclose(pieces.sum(axis=1), weights + [1 - sum(weights)])
    assert np.all(pieces[:-1, -1] == 0)
    assert [r[0] for r in contributions(3)] == [1, 3]
    assert [r[0] for r in contributions(4)] == [2, 4]
    assert pieces[1, 3] / pieces[:, 3].sum() == pytest.approx(6 / 7)
    assert pieces[2, 4] / pieces[:, 4].sum() == pytest.approx(24 / 25)
    assert pieces[:, 3].sum() == pytest.approx(7 * exp(-2) / 6)
    assert contributions(0) == [(0, exp(-2), 1.0, exp(-2))]


@pytest.mark.parametrize("months", PERIODS)
def test_independent_split_and_tail(months):
    # Independently marked Poisson events yield independent counts of the two sizes.
    mu = months / 12
    expected = [
        exp(-2 * mu)
        * sum(mu ** (j - 2 * k) / (factorial(k) * factorial(j - 3 * k)) for k in range(j // 3 + 1))
        for j in range(10)
    ]
    table = panjer(months)
    np.testing.assert_allclose(table[:-1], expected, rtol=2e-14)
    assert table[-1] == pytest.approx(1 - sum(expected), abs=1e-14)
    assert table.sum() == pytest.approx(1)
    # No renormalization. A longer recursion redistributes only the pooled bin.
    longer = panjer_recursion(
        [0, 0.5, 0, 0.5],
        "poisson",
        frequency_params={"mean": 2 * mu},
        grid_step=500,
        max_aggregate=18,
    )
    np.testing.assert_allclose(table[:-1], longer.pmf[:10], atol=1e-15)
    assert table[-1] == pytest.approx(longer.pmf[10:].sum() + longer.survival(9000))


@pytest.mark.parametrize("months", PERIODS)
def test_seeded_period_totals_with_monte_carlo_tolerance(months):
    record = simulate(months, INITIAL_SEED)
    assert np.all((0 <= record.large) & (record.large <= record.count))
    np.testing.assert_array_equal(
        record.totals, 500 * (record.count - record.large) + 1500 * record.large
    )
    np.testing.assert_array_equal(record.totals == 0, record.count == 0)
    counts = record.histogram()
    assert counts.sum() == SIZE
    assert counts[-1] == np.count_nonzero(record.totals > 4500)
    assert counts[-2] == np.count_nonzero(record.totals == 4500)
    p = panjer(months)
    assert np.all(abs(counts / SIZE - p) < 6 * np.sqrt(p * (1 - p) / SIZE))
    m = months / 6
    assert abs(record.totals.mean() - 1000 * m) < 6 * sqrt(1_250_000 * m / SIZE)
    if months == 12:
        assert counts[[0, 3, -1]].tolist() == [1341, 1536, 621]
        assert record.totals.mean() == 2012.45


def test_zero_amount_extension():
    law = panjer_recursion(
        [0.2, 0.4, 0, 0.4], "poisson", frequency_params={"mean": 1}, max_aggregate=9
    )
    assert law.pmf[0] == pytest.approx(exp(-0.8))


@pytest.mark.parametrize("compact", [False, True])
def test_accessible_graphs(compact):
    table = panjer(12)
    drawings = [fixed_chart(n, conditional(n), STEP, compact=compact) for n in range(4)]
    drawings += [
        aggregate_chart(STEP, table, layers=layers(), selected=3, compact=compact),
        aggregate_chart(
            STEP, table, observed=simulate(12, 104).histogram() / SIZE, compact=compact
        ),
    ]
    for drawing in drawings:
        svg = ElementTree.fromstring(drawing)
        assert svg.get("aria-label")
        for rect in svg.findall(".//{*}rect"):
            assert float(rect.get("height")) >= 0
    assert "Above €4,500" in drawings[-1] and "6.21% vs 6.13%" in drawings[-1]


def test_notebook_replays_all_four_horizons():
    path = Path(__file__).resolve().parents[1] / "notebooks/validation/f04_aggregate_loss.ipynb"
    scope = {}
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        # Execute the import cell and the computational definitions without plotting.
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith(
            ("from itertools", "def draw_periods")
        ):
            exec(compile(source.split("counts, large, totals =")[0], path.name, "exec"), scope)
    for months in PERIODS:
        record = simulate(months, 105)
        expected = scope["draw_periods"](months, 105)
        for values, check in zip((record.count, record.large, record.totals), expected):
            np.testing.assert_array_equal(values, check)


@pytest.mark.parametrize("value", [True, -1, 0.5, None, "two", np.inf, np.nan])
def test_invalid_arguments(value):
    for method in (conditional, contributions, panjer):
        with pytest.raises(ValueError):
            method(value)
    with pytest.raises(ValueError):
        simulate(12, value)


def test_invalid_grid_and_period():
    for method in (conditional, contributions):
        with pytest.raises(ValueError):
            method(10)
    with pytest.raises(ValueError):
        simulate(7, 104)
