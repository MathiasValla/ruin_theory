"""Shared coercions for numerical kernels. Model-specific constraints stay with callers."""

from __future__ import annotations

import math
import operator

import numpy as np
from numpy.typing import ArrayLike


def _finite_float(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_float(value: float, name: str) -> float:
    result = _finite_float(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative_float(value: float, name: str) -> float:
    result = _finite_float(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _numeric_input(value: float, name: str) -> float:
    # The discrete-time APIs distinguish non-numeric inputs from invalid values.
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be numeric") from exc


def _finite_positive(value: float, name: str) -> float:
    return _positive_float(_numeric_input(value, name), name)


def _finite_nonnegative(value: float, name: str) -> float:
    return _nonnegative_float(_numeric_input(value, name), name)


def _probability(
    value: float, name: str, *, include_zero: bool = True, include_one: bool = True
) -> float:
    result = float(value)
    lower_ok = result >= 0.0 if include_zero else result > 0.0
    upper_ok = result <= 1.0 if include_one else result < 1.0
    if not (lower_ok and upper_ok):
        interval = ("[" if include_zero else "(") + "0, 1" + ("]" if include_one else ")")
        raise ValueError(f"{name} must be in {interval}")
    return result


def _index(value: int, name: str) -> int:
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc


def _nonnegative_int(value: int, name: str = "n") -> int:
    result = _index(value, name)
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _positive_int(value: int, name: str) -> int:
    result = _index(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _positive_integer_value(value: int, name: str) -> int:
    """Some model parameters also accept integer-valued floats, unlike array indices."""
    result = int(value)
    if result != value or result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _as_float_array(values: ArrayLike, name: str = "x") -> np.ndarray:
    """Allow infinite arguments, e.g. for distribution functions."""
    array = np.asarray(values, dtype=float)
    if np.any(np.isnan(array)):
        raise ValueError(f"{name} must not contain NaN")
    return array


def _nonnegative_array(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(array)) or np.any(array < 0.0):
        raise ValueError(f"{name} must contain finite non-negative values")
    return array


def _square_matrix(values: ArrayLike, name: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError(f"{name} must be a non-empty square matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain finite values")
    return matrix


def _as_1d_float(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must contain at least one value")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _copy_finite_vector(values: ArrayLike, name: str) -> np.ndarray:
    """Return an owned vector for storage or in-place operations."""
    return _as_1d_float(values, name).copy()


def _as_1d_nonnegative(values: ArrayLike, name: str, size: int | None = None) -> np.ndarray:
    array = _as_1d_float(values, name)
    if size is not None and array.size != size:
        raise ValueError(f"{name} must contain {size} values")
    if np.any(array < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return array


def _copy_nonnegative_vector(values: ArrayLike, name: str) -> np.ndarray:
    return _as_1d_nonnegative(values, name).copy()


def _positive_array(values: ArrayLike, name: str) -> np.ndarray:
    array = _as_1d_float(values, name)
    if np.any(array <= 0.0):
        raise ValueError(f"{name} must contain finite positive values")
    return array


def _maybe_scalar(values: np.ndarray, original: ArrayLike) -> float | np.ndarray:
    return float(values.item()) if np.ndim(original) == 0 else values


def _aggregate_by_counts(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Sum consecutive batches of claims, skipping empty batches in reduceat."""
    totals = np.zeros(counts.size, dtype=float)
    if values.size:
        starts = np.r_[0, np.cumsum(counts[:-1])]
        nonzero = counts > 0
        totals[nonzero] = np.add.reduceat(values, starts[nonzero])
    return totals


def _lattice_cdf(
    support: np.ndarray, cumulative: np.ndarray, thresholds: np.ndarray
) -> np.ndarray:
    """Right-continuous CDF on sorted support; retain any truncation of total mass."""
    indices = np.searchsorted(support, thresholds, side="right") - 1
    result = np.zeros_like(thresholds, dtype=float)
    valid = indices >= 0
    result[valid] = cumulative[indices[valid]]
    return result


def _empirical_exceedance(samples: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """P(X > u); use a single sort when the grid warrants it."""
    n = samples.size
    if thresholds.size <= math.log2(n):
        values = np.array([np.mean(samples > level) for level in thresholds.ravel()])
        return values.reshape(thresholds.shape)
    below = np.searchsorted(np.sort(samples), thresholds.ravel(), side="right")
    return ((n - below) / n).reshape(thresholds.shape)
