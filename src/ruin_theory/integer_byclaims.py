"""Discrete INAR/BINAR by-claim simulation models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._numeric import (
    _aggregate_by_counts,
    _as_1d_nonnegative,
    _finite_float,
    _nonnegative_float,
    _positive_int,
    _probability,
)
from .distributions import ClaimDistribution, _gamma_parameters
from .results import (
    RuinEstimate,
    _ruin_estimate_from_flags,
    _validate_interval,
)


def _claim_distributions(
    values: tuple[ClaimDistribution, ...],
    size: int,
) -> tuple[ClaimDistribution, ...]:
    distributions = tuple(values)
    if len(distributions) != size:
        raise ValueError(f"expected {size} claim distributions")
    if not all(isinstance(distribution, ClaimDistribution) for distribution in distributions):
        raise TypeError("claim distributions must be ClaimDistribution instances")
    return distributions


def _expected_loss(count: float, distribution: ClaimDistribution) -> float:
    return 0.0 if count == 0.0 else count * distribution.mean()


@dataclass(frozen=True)
class IntegerByClaimPath:
    """One simulated discrete reserve path with dependent by-claim counts."""

    reserves: np.ndarray
    primary_counts: np.ndarray
    byclaim_counts: np.ndarray
    primary_losses: np.ndarray
    byclaim_losses: np.ndarray
    ruin_time: int | None
    initial_capital: float
    premium_per_period: float
    ruin_threshold: float = 0.0

    @property
    def ruined(self) -> bool:
        return self.ruin_time is not None

    @property
    def terminal_reserve(self) -> float:
        return float(self.reserves[-1])

    @property
    def minimum_reserve(self) -> float:
        return float(np.min(self.reserves))


@dataclass(frozen=True)
class INARByClaimModel:
    """Univariate INAR(1) by-claim reserve model.

    Primary counts are iid Poisson with mean `primary_count_mean`. By-claim
    counts satisfy `M_k = rho o M_{k-1} + N_k`, with initialization
    `M_0 = rho o Q_0 + N_0` and `Q_0 ~ Poisson(initial_byclaim_mean)`.
    """

    initial_capital: float
    premium_per_period: float
    primary_count_mean: float
    initial_byclaim_mean: float
    reproduction: float
    primary_distribution: ClaimDistribution
    byclaim_distribution: ClaimDistribution
    name: str = "inar_byclaim"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "initial_capital",
            _nonnegative_float(self.initial_capital, "initial_capital"),
        )
        object.__setattr__(
            self,
            "premium_per_period",
            _nonnegative_float(self.premium_per_period, "premium_per_period"),
        )
        object.__setattr__(
            self,
            "primary_count_mean",
            _nonnegative_float(self.primary_count_mean, "primary_count_mean"),
        )
        object.__setattr__(
            self,
            "initial_byclaim_mean",
            _nonnegative_float(self.initial_byclaim_mean, "initial_byclaim_mean"),
        )
        object.__setattr__(self, "reproduction", _probability(self.reproduction, "reproduction"))
        if not isinstance(self.primary_distribution, ClaimDistribution):
            raise TypeError("primary_distribution must be a ClaimDistribution")
        if not isinstance(self.byclaim_distribution, ClaimDistribution):
            raise TypeError("byclaim_distribution must be a ClaimDistribution")

    @property
    def dimension(self) -> int:
        return 1

    @property
    def primary_distributions(self) -> tuple[ClaimDistribution, ...]:
        return (self.primary_distribution,)

    @property
    def byclaim_distributions(self) -> tuple[ClaimDistribution, ...]:
        return (self.byclaim_distribution,)

    def expected_byclaim_counts(self, periods: int) -> np.ndarray:
        period_count = _positive_int(periods, "periods")
        values = np.empty(period_count, dtype=float)
        previous = self.reproduction * self.initial_byclaim_mean + self.primary_count_mean
        values[0] = previous
        for index in range(1, period_count):
            previous = self.reproduction * previous + self.primary_count_mean
            values[index] = previous
        return values

    def expected_terminal_reserve(self, periods: int) -> float:
        period_count = _positive_int(periods, "periods")
        primary_cost = _expected_loss(
            period_count * self.primary_count_mean, self.primary_distribution,
        )
        previous = self.reproduction * self.initial_byclaim_mean + self.primary_count_mean
        byclaim_count_sum = 0.0
        for _ in range(period_count):
            byclaim_count_sum += previous
            previous = self.reproduction * previous + self.primary_count_mean
        byclaim_cost = _expected_loss(byclaim_count_sum, self.byclaim_distribution)
        return float(
            self.initial_capital
            + period_count * self.premium_per_period
            - primary_cost
            - byclaim_cost,
        )


@dataclass(frozen=True)
class BINARByClaimModel:
    """Bivariate BINAR(1) by-claim reserve model."""

    initial_capital: float
    premium_per_period: float
    primary_count_means: tuple[float, float]
    initial_byclaim_means: tuple[float, float]
    reproduction_matrix: tuple[tuple[float, float], tuple[float, float]]
    primary_distributions: tuple[ClaimDistribution, ClaimDistribution]
    byclaim_distributions: tuple[ClaimDistribution, ClaimDistribution]
    name: str = "binar_byclaim"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "initial_capital",
            _nonnegative_float(self.initial_capital, "initial_capital"),
        )
        object.__setattr__(
            self,
            "premium_per_period",
            _nonnegative_float(self.premium_per_period, "premium_per_period"),
        )
        primary_means = _as_1d_nonnegative(self.primary_count_means, "primary_count_means", 2)
        initial_means = _as_1d_nonnegative(self.initial_byclaim_means, "initial_byclaim_means", 2)
        matrix = np.asarray(self.reproduction_matrix, dtype=float)
        if matrix.shape != (2, 2):
            raise ValueError("reproduction_matrix must have shape (2, 2)")
        if np.any(~np.isfinite(matrix)) or np.any((matrix < 0.0) | (matrix > 1.0)):
            raise ValueError("reproduction_matrix entries must lie in [0, 1]")
        object.__setattr__(self, "primary_count_means", tuple(float(x) for x in primary_means))
        object.__setattr__(self, "initial_byclaim_means", tuple(float(x) for x in initial_means))
        object.__setattr__(
            self,
            "reproduction_matrix",
            tuple(tuple(float(x) for x in row) for row in matrix),
        )
        object.__setattr__(
            self,
            "primary_distributions",
            _claim_distributions(self.primary_distributions, 2),
        )
        object.__setattr__(
            self,
            "byclaim_distributions",
            _claim_distributions(self.byclaim_distributions, 2),
        )

    @property
    def dimension(self) -> int:
        return 2

    def reproduction_array(self) -> np.ndarray:
        return np.asarray(self.reproduction_matrix, dtype=float)

    def expected_byclaim_counts(self, periods: int) -> np.ndarray:
        period_count = _positive_int(periods, "periods")
        matrix = self.reproduction_array()
        innovations = np.asarray(self.primary_count_means, dtype=float)
        previous = matrix @ np.asarray(self.initial_byclaim_means, dtype=float) + innovations
        values = np.empty((period_count, 2), dtype=float)
        values[0] = previous
        for index in range(1, period_count):
            previous = matrix @ previous + innovations
            values[index] = previous
        return values

    def expected_terminal_reserve(self, periods: int) -> float:
        period_count = _positive_int(periods, "periods")
        primary_means = np.asarray(self.primary_count_means, dtype=float)
        primary_cost = sum(
            _expected_loss(period_count * count, distribution)
            for count, distribution in zip(primary_means, self.primary_distributions)
        )
        matrix = self.reproduction_array()
        previous = matrix @ np.asarray(self.initial_byclaim_means, dtype=float) + primary_means
        byclaim_cost = 0.0
        for _ in range(period_count):
            byclaim_cost += sum(
                _expected_loss(count, distribution)
                for count, distribution in zip(previous, self.byclaim_distributions)
            )
            previous = matrix @ previous + primary_means
        return float(
            self.initial_capital
            + period_count * self.premium_per_period
            - primary_cost
            - byclaim_cost,
        )


def _compound_sums(
    distribution: ClaimDistribution,
    counts: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    integer_counts = np.asarray(counts, dtype=int)
    if np.any(integer_counts < 0):
        raise ValueError("counts must be non-negative")
    if distribution.name == "deterministic":
        return integer_counts.astype(float) * float(distribution.metadata["value"])

    result = np.zeros(integer_counts.size, dtype=float)
    positive = integer_counts > 0
    if not np.any(positive):
        return result

    if distribution.name == "exponential":
        rate = float(distribution.metadata["rate"])
        result[positive] = rng.gamma(shape=integer_counts[positive], scale=1.0 / rate)
        return result
    if distribution.name in {"gamma", "erlang"}:
        shape, scale = _gamma_parameters(distribution)
        result[positive] = rng.gamma(shape=integer_counts[positive] * shape, scale=scale)
        return result

    total = int(integer_counts.sum())
    samples = np.asarray(distribution.sample(total, rng=rng), dtype=float)
    if samples.shape != (total,):
        raise ValueError("claim distribution must return one value per sampled claim")
    if np.any(~np.isfinite(samples)) or np.any(samples < 0.0):
        raise ValueError("claim severities must be finite and non-negative")
    return _aggregate_by_counts(samples, integer_counts)


def _sample_counts(
    model: INARByClaimModel | BINARByClaimModel,
    n_paths: int,
    rng: np.random.Generator,
    previous: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    # Draw primaries before the first ancestors to preserve seeded trajectories.
    if isinstance(model, INARByClaimModel):
        primary = rng.poisson(model.primary_count_mean, size=(n_paths, 1))
        ancestors = (
            rng.poisson(model.initial_byclaim_mean, size=n_paths)
            if previous is None else previous[:, 0]
        )
        byclaims = rng.binomial(ancestors, model.reproduction).reshape(n_paths, 1) + primary
    else:
        primary = rng.poisson(model.primary_count_means, size=(n_paths, 2))
        if previous is None:
            previous = rng.poisson(model.initial_byclaim_means, size=(n_paths, 2))
        matrix = model.reproduction_array()
        byclaims = primary.copy()
        for target in range(2):
            for source in range(2):
                byclaims[:, target] += rng.binomial(previous[:, source], matrix[target, source])
    return primary.astype(int, copy=False), byclaims.astype(int, copy=False)


def _losses_by_type(
    distributions: tuple[ClaimDistribution, ...],
    counts: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    losses = np.empty(counts.shape, dtype=float)
    for index, distribution in enumerate(distributions):
        losses[:, index] = _compound_sums(distribution, counts[:, index], rng)
    return losses


def _total_losses_by_type(
    distributions: tuple[ClaimDistribution, ...],
    counts: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    total = np.zeros(counts.shape[0], dtype=float)
    for index, distribution in enumerate(distributions):
        total += _compound_sums(distribution, counts[:, index], rng)
    return total


def _ruined(
    values: float | np.ndarray, threshold: float, inclusive: bool
) -> bool | np.ndarray:
    return values <= threshold if inclusive else values < threshold


def simulate_integer_byclaim_path(
    model: INARByClaimModel | BINARByClaimModel,
    periods: int,
    *,
    seed: int | None | np.random.Generator = None,
    stop_at_ruin: bool = True,
    ruin_threshold: float = 0.0,
    ruin_inclusive: bool = True,
) -> IntegerByClaimPath:
    """Simulate one INAR/BINAR by-claim reserve trajectory."""

    period_count = _positive_int(periods, "periods")
    threshold = _finite_float(ruin_threshold, "ruin_threshold")
    rng = np.random.default_rng(seed)
    reserves = [float(model.initial_capital)]
    primary_counts: list[np.ndarray] = []
    byclaim_counts: list[np.ndarray] = []
    primary_losses: list[np.ndarray] = []
    byclaim_losses: list[np.ndarray] = []
    previous_byclaims: np.ndarray | None = None
    ruin_time: int | None = None

    for period in range(period_count):
        primary, byclaims = _sample_counts(model, 1, rng, previous_byclaims)
        previous_byclaims = byclaims
        primary_loss = _losses_by_type(model.primary_distributions, primary, rng)
        byclaim_loss = _losses_by_type(model.byclaim_distributions, byclaims, rng)
        reserve = (
            reserves[-1]
            + model.premium_per_period
            - float(primary_loss.sum() + byclaim_loss.sum())
        )

        primary_counts.append(primary[0].copy())
        byclaim_counts.append(byclaims[0].copy())
        primary_losses.append(primary_loss[0].copy())
        byclaim_losses.append(byclaim_loss[0].copy())
        reserves.append(float(reserve))
        if ruin_time is None and _ruined(reserve, threshold, ruin_inclusive):
            ruin_time = period + 1
            if stop_at_ruin:
                break

    return IntegerByClaimPath(
        reserves=np.asarray(reserves, dtype=float),
        primary_counts=np.asarray(primary_counts, dtype=int),
        byclaim_counts=np.asarray(byclaim_counts, dtype=int),
        primary_losses=np.asarray(primary_losses, dtype=float),
        byclaim_losses=np.asarray(byclaim_losses, dtype=float),
        ruin_time=ruin_time,
        initial_capital=float(model.initial_capital),
        premium_per_period=float(model.premium_per_period),
        ruin_threshold=threshold,
    )


def simulate_inar_byclaim_path(
    model: INARByClaimModel,
    periods: int,
    *,
    seed: int | None | np.random.Generator = None,
    stop_at_ruin: bool = True,
    ruin_threshold: float = 0.0,
    ruin_inclusive: bool = True,
) -> IntegerByClaimPath:
    """Simulate one univariate INAR by-claim reserve trajectory."""

    if not isinstance(model, INARByClaimModel):
        raise TypeError("model must be an INARByClaimModel")
    return simulate_integer_byclaim_path(
        model,
        periods,
        seed=seed,
        stop_at_ruin=stop_at_ruin,
        ruin_threshold=ruin_threshold,
        ruin_inclusive=ruin_inclusive,
    )


def simulate_binar_byclaim_path(
    model: BINARByClaimModel,
    periods: int,
    *,
    seed: int | None | np.random.Generator = None,
    stop_at_ruin: bool = True,
    ruin_threshold: float = 0.0,
    ruin_inclusive: bool = True,
) -> IntegerByClaimPath:
    """Simulate one bivariate BINAR by-claim reserve trajectory."""

    if not isinstance(model, BINARByClaimModel):
        raise TypeError("model must be a BINARByClaimModel")
    return simulate_integer_byclaim_path(
        model,
        periods,
        seed=seed,
        stop_at_ruin=stop_at_ruin,
        ruin_threshold=ruin_threshold,
        ruin_inclusive=ruin_inclusive,
    )


def _simulate_reserves(
    model: INARByClaimModel | BINARByClaimModel,
    period_count: int,
    simulation_count: int,
    rng: np.random.Generator,
    *,
    ruin_times: np.ndarray | None = None,
    threshold: float = 0.0,
    inclusive: bool = True,
) -> np.ndarray:
    """Track first crossings only when the caller requests ruin times."""
    reserves = np.full(simulation_count, float(model.initial_capital), dtype=float)
    previous_byclaims: np.ndarray | None = None
    for period in range(1, period_count + 1):
        primary, byclaims = _sample_counts(model, simulation_count, rng, previous_byclaims)
        previous_byclaims = byclaims
        reserves += model.premium_per_period
        reserves -= _total_losses_by_type(model.primary_distributions, primary, rng)
        reserves -= _total_losses_by_type(model.byclaim_distributions, byclaims, rng)
        if ruin_times is not None:
            newly_ruined = np.isinf(ruin_times) & _ruined(reserves, threshold, inclusive)
            ruin_times[newly_ruined] = period
    return reserves


def simulate_integer_byclaim_terminal_reserves(
    model: INARByClaimModel | BINARByClaimModel,
    periods: int,
    *,
    n_simulations: int,
    seed: int | None | np.random.Generator = None,
) -> np.ndarray:
    """Vectorized terminal reserves for INAR/BINAR by-claim models."""

    period_count = _positive_int(periods, "periods")
    simulation_count = _positive_int(n_simulations, "n_simulations")
    rng = np.random.default_rng(seed)
    return _simulate_reserves(model, period_count, simulation_count, rng)


def simulate_inar_byclaim_terminal_reserves(
    model: INARByClaimModel,
    periods: int,
    *,
    n_simulations: int,
    seed: int | None | np.random.Generator = None,
) -> np.ndarray:
    """Vectorized terminal reserves for an INAR by-claim model."""

    if not isinstance(model, INARByClaimModel):
        raise TypeError("model must be an INARByClaimModel")
    return simulate_integer_byclaim_terminal_reserves(
        model,
        periods,
        n_simulations=n_simulations,
        seed=seed,
    )


def simulate_binar_byclaim_terminal_reserves(
    model: BINARByClaimModel,
    periods: int,
    *,
    n_simulations: int,
    seed: int | None | np.random.Generator = None,
) -> np.ndarray:
    """Vectorized terminal reserves for a BINAR by-claim model."""

    if not isinstance(model, BINARByClaimModel):
        raise TypeError("model must be a BINARByClaimModel")
    return simulate_integer_byclaim_terminal_reserves(
        model,
        periods,
        n_simulations=n_simulations,
        seed=seed,
    )


def estimate_integer_byclaim_ruin_probability(
    model: INARByClaimModel | BINARByClaimModel,
    periods: int,
    *,
    n_simulations: int = 10_000,
    ci_level: float = 0.95,
    ci_method: str = "wilson",
    seed: int | None | np.random.Generator = None,
    ruin_threshold: float = 0.0,
    ruin_inclusive: bool = True,
) -> RuinEstimate:
    """Vectorized finite-horizon ruin estimate for INAR/BINAR models.

    Returns a `RuinEstimate` with discrete ruin times in period units.
    """

    period_count = _positive_int(periods, "periods")
    simulation_count = _positive_int(n_simulations, "n_simulations")
    method = _validate_interval(ci_level, ci_method)
    threshold = _finite_float(ruin_threshold, "ruin_threshold")
    rng = np.random.default_rng(seed)
    ruin_times = np.full(simulation_count, np.inf)
    _simulate_reserves(
        model, period_count, simulation_count, rng,
        ruin_times=ruin_times, threshold=threshold, inclusive=ruin_inclusive,
    )
    return _ruin_estimate_from_flags(
        np.isfinite(ruin_times), ruin_times, horizon=period_count, ci_level=ci_level, ci_method=method
    )


def estimate_inar_byclaim_ruin_probability(
    model: INARByClaimModel,
    periods: int,
    *,
    n_simulations: int = 10_000,
    ci_level: float = 0.95,
    ci_method: str = "wilson",
    seed: int | None | np.random.Generator = None,
    ruin_threshold: float = 0.0,
    ruin_inclusive: bool = True,
) -> RuinEstimate:
    """Estimate finite-horizon ruin probability for an INAR by-claim model."""

    if not isinstance(model, INARByClaimModel):
        raise TypeError("model must be an INARByClaimModel")
    return estimate_integer_byclaim_ruin_probability(
        model,
        periods,
        n_simulations=n_simulations,
        ci_level=ci_level,
        ci_method=ci_method,
        seed=seed,
        ruin_threshold=ruin_threshold,
        ruin_inclusive=ruin_inclusive,
    )


def estimate_binar_byclaim_ruin_probability(
    model: BINARByClaimModel,
    periods: int,
    *,
    n_simulations: int = 10_000,
    ci_level: float = 0.95,
    ci_method: str = "wilson",
    seed: int | None | np.random.Generator = None,
    ruin_threshold: float = 0.0,
    ruin_inclusive: bool = True,
) -> RuinEstimate:
    """Estimate finite-horizon ruin probability for a BINAR by-claim model."""

    if not isinstance(model, BINARByClaimModel):
        raise TypeError("model must be a BINARByClaimModel")
    return estimate_integer_byclaim_ruin_probability(
        model,
        periods,
        n_simulations=n_simulations,
        ci_level=ci_level,
        ci_method=ci_method,
        seed=seed,
        ruin_threshold=ruin_threshold,
        ruin_inclusive=ruin_inclusive,
    )
