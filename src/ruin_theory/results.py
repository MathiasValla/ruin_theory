"""Result containers."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class SimulationPath:
    """A piecewise-linear reserve trajectory with jumps at claim times."""

    times: np.ndarray
    reserves: np.ndarray
    claim_times: np.ndarray
    claim_sizes: np.ndarray
    ruin_time: float | None
    horizon: float
    initial_capital: float
    premium_rate: float
    injection_times: np.ndarray = field(default_factory=lambda: np.empty(0))
    injection_sizes: np.ndarray = field(default_factory=lambda: np.empty(0))

    @property
    def ruined(self) -> bool:
        return self.ruin_time is not None

    @property
    def terminal_reserve(self) -> float:
        return float(self.reserves[-1])

    @property
    def minimum_reserve(self) -> float:
        return float(np.min(self.reserves))

    def _ruin_reserve_index(self) -> int | None:
        if self.ruin_time is None:
            return None
        times = np.asarray(self.times, dtype=float)
        reserves = np.asarray(self.reserves, dtype=float)
        at_ruin = (times == self.ruin_time) & (reserves < 0.0)
        candidates = np.flatnonzero(at_ruin)
        if candidates.size:
            return int(candidates[0])
        candidates = np.flatnonzero(reserves < 0.0)
        if candidates.size:
            return int(candidates[0])
        return None

    @property
    def surplus_before_ruin(self) -> float | None:
        index = self._ruin_reserve_index()
        if index is None or index == 0:
            return None
        return float(self.reserves[index - 1])

    @property
    def deficit_at_ruin(self) -> float | None:
        index = self._ruin_reserve_index()
        if index is None:
            return None
        return float(max(-self.reserves[index], 0.0))

    @property
    def claim_causing_ruin(self) -> float | None:
        if self.ruin_time is None:
            return None
        claim_times = np.asarray(self.claim_times, dtype=float)
        claim_sizes = np.asarray(self.claim_sizes, dtype=float)
        candidates = np.flatnonzero(claim_times == self.ruin_time)
        if candidates.size:
            return float(claim_sizes[candidates[0]])
        surplus = self.surplus_before_ruin
        deficit = self.deficit_at_ruin
        if surplus is None or deficit is None:
            return None
        return float(surplus + deficit)


@dataclass(frozen=True)
class RuinEstimate:
    """Monte Carlo ruin estimate with confidence interval metadata."""

    probability: float
    standard_error: float
    ci_low: float
    ci_high: float
    n_simulations: int
    horizon: float | None
    ruin_times: np.ndarray
    ci_method: str = "wilson"

    @property
    def expected_time_to_ruin(self) -> float:
        finite = self.ruin_times[np.isfinite(self.ruin_times)]
        if finite.size == 0:
            return float("inf")
        return float(np.mean(finite))


def _standard_error(values: np.ndarray) -> float:
    return 0.0 if values.size == 1 else float(np.std(values, ddof=1) / math.sqrt(values.size))


def _validate_interval(ci_level: float, ci_method: str) -> str:
    if not 0.0 < ci_level < 1.0:
        raise ValueError("ci_level must lie in (0, 1)")
    method = ci_method.lower()
    if method not in {"wilson", "normal"}:
        raise ValueError("ci_method must be 'wilson' or 'normal'")
    return method


def _ruin_estimate_from_flags(
    ruined: np.ndarray,
    ruin_times: np.ndarray,
    *,
    horizon: float,
    ci_level: float,
    ci_method: str,
) -> RuinEstimate:
    n = ruined.size
    probability = float(np.mean(ruined))
    standard_error = math.sqrt(max(probability * (1.0 - probability), 0.0) / n)
    z = float(stats.norm.ppf(0.5 + ci_level / 2.0))
    if ci_method == "wilson":
        denominator = 1.0 + z**2 / n
        center = (probability + z**2 / (2.0 * n)) / denominator
        half_width = (
            z
            * math.sqrt(probability * (1.0 - probability) / n + z**2 / (4.0 * n**2))
            / denominator
        )
        ci_low = max(0.0, center - half_width)
        ci_high = min(1.0, center + half_width)
    else:
        ci_low = max(0.0, probability - z * standard_error)
        ci_high = min(1.0, probability + z * standard_error)
    return RuinEstimate(
        probability=probability,
        standard_error=standard_error,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        n_simulations=int(n),
        horizon=float(horizon),
        ruin_times=ruin_times,
        ci_method=ci_method,
    )


@dataclass(frozen=True)
class RuinSensitivityEstimate:
    """Loisel-Privault finite-time ruin sensitivity estimate.

    ``density`` estimates the density of the running infimum ``M_[0,T]`` at
    ``-surplus``. For the ordinary, unconditional finite-time ruin probability
    this gives ``d psi(u,T) / du = -density``.
    """

    surplus: np.ndarray
    infimum_points: np.ndarray
    density: np.ndarray
    standard_error: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    n_simulations: int
    horizon: float
    claim_arrival_rate: float
    conditional_on_claim: bool = False
    method: str = "loisel-privault-ibp"
    pathwise_density: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))

    @property
    def ruin_probability_derivative(self) -> np.ndarray:
        return -self.density

    @property
    def derivative_ci_low(self) -> np.ndarray:
        return -self.ci_high

    @property
    def derivative_ci_high(self) -> np.ndarray:
        return -self.ci_low


@dataclass(frozen=True)
class GerberShiuResult:
    """Monte Carlo estimate of a discounted penalty at ruin."""

    estimate: float
    standard_error: float
    ci_low: float
    ci_high: float
    n_simulations: int
    horizon: float | None
    discount_rate: float
    penalty_values: np.ndarray
    discounted_penalties: np.ndarray
    ruin_times: np.ndarray
    surplus_before_ruin: np.ndarray
    deficits_at_ruin: np.ndarray
    claim_causing_ruin: np.ndarray
    ci_method: str = "normal"

    @property
    def ruined(self) -> np.ndarray:
        return np.isfinite(self.ruin_times)

    @property
    def ruin_probability(self) -> float:
        return float(np.mean(self.ruined))

    @property
    def mean_surplus_before_ruin(self) -> float:
        values = self.surplus_before_ruin[self.ruined]
        values = values[np.isfinite(values)]
        return float(np.mean(values)) if values.size else float("nan")

    @property
    def mean_deficit_at_ruin(self) -> float:
        values = self.deficits_at_ruin[self.ruined]
        values = values[np.isfinite(values)]
        return float(np.mean(values)) if values.size else float("nan")
