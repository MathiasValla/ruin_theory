"""Regression checks at the boundaries between numerical kernels and reports."""

import numpy as np
import pytest

from examples import r_actuar_package_python as report
from examples import reproduce_r_actuar_package as console
from ruin_theory import AnnualRuinTimeEstimate, matrix_exponential, phase_type
from ruin_theory._numeric import (
    _aggregate_by_counts,
    _copy_nonnegative_vector,
    _empirical_exceedance,
    _positive_int,
    _positive_integer_value,
)


def test_counts_with_empty_batches_and_tied_thresholds():
    totals = _aggregate_by_counts(np.array([2, 1, 3]), np.array([0, 2, 0, 1, 0]))
    np.testing.assert_array_equal(totals, [0, 3, 0, 3, 0])
    np.testing.assert_array_equal(_aggregate_by_counts(np.array([]), np.zeros(2, int)), [0, 0])
    grid = np.array([[0, 2], [3, np.inf]])
    np.testing.assert_array_equal(_empirical_exceedance(totals, grid), [[0.4, 0.4], [0, 0]])
    assert _empirical_exceedance(totals, np.array(3.0)) == 0


def test_owned_vectors_and_integer_contracts():
    source = np.array([1.0, 2.0])
    _copy_nonnegative_vector(source, "weights")[0] = 0
    assert source[0] == 1
    assert _positive_integer_value(2.0, "count") == 2
    with pytest.raises(TypeError):
        _positive_int(2.0, "periods")
    with pytest.raises(ValueError):
        _positive_integer_value(2.5, "count")


def test_matrix_laws_share_support_and_transform_conventions():
    x = np.array([[-np.inf, -1.0], [0.0, np.inf]])
    for law in (phase_type([1], [[-2]]), matrix_exponential([1], [[-2]])):
        np.testing.assert_array_equal(law.survival(x), [[1, 1], [1, 0]])
        np.testing.assert_array_equal(law.pdf(x), [[0, 0], [2, 0]])
        assert law.laplace(1) == pytest.approx(2 / 3)
        assert law.mgf(2) == np.inf


def test_cached_times_laplace_and_monte_carlo_error():
    result = AnnualRuinTimeEstimate.from_times([2, 4], 2)
    assert result.mean_ratio == 1.5
    assert result.standard_error == pytest.approx(1)
    mean, se = result.empirical_laplace([[0, np.log(2)]])
    np.testing.assert_allclose(mean, [[1, 0.375]])
    np.testing.assert_allclose(se, [[0, 0.125]])
    for invalid in ([1], [1, np.inf], [1, 0]):
        with pytest.raises(ValueError):
            AnnualRuinTimeEstimate.from_times(invalid, 2)


def test_actuar_reports_use_the_same_source(capsys):
    assert report.compute_actuar_tables is console.compute_actuar_tables
    console.main()
    output = capsys.readouterr().out
    assert "Adjustment coefficient: 0.1667" in output
    assert "0.6719160  0.83333" in output
    np.testing.assert_allclose(console.heavy_tail_approximation([4.0]), [5 / 16])
