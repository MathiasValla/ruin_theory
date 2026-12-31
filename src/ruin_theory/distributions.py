"""Claim severity distributions used by the risk-process layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy import linalg, stats

from ._numeric import (
    _as_float_array,
    _copy_finite_vector,
    _finite_float,
    _nonnegative_float,
    _nonnegative_int,
    _positive_float,
    _square_matrix,
)


ArrayFunction = Callable[[ArrayLike], np.ndarray]
RandomFunction = Callable[[np.random.Generator, int], np.ndarray]
MomentFunction = Callable[[float], float]


def _phase_type_inputs(
    initial_probabilities: ArrayLike,
    subgenerator: ArrayLike,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    initial = _copy_finite_vector(initial_probabilities, "initial_probabilities")
    if np.any(initial < 0.0):
        raise ValueError("initial_probabilities must be non-negative")
    if not np.isclose(float(initial.sum()), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("initial_probabilities must sum to one")

    matrix = _square_matrix(subgenerator, "subgenerator")
    if matrix.shape[0] != initial.size:
        raise ValueError("initial_probabilities and subgenerator dimensions must match")

    diagonal = np.diag(matrix)
    if np.any(diagonal >= 0.0):
        raise ValueError("subgenerator diagonal entries must be negative")
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    if np.any(off_diagonal < -1e-12):
        raise ValueError("subgenerator off-diagonal entries must be non-negative")

    row_sums = matrix.sum(axis=1)
    if np.any(row_sums > 1e-10):
        raise ValueError("subgenerator row sums must be non-positive")
    exit_rates = -row_sums
    if np.any(exit_rates < -1e-10):
        raise ValueError("subgenerator exit rates must be non-negative")

    eigenvalues = linalg.eigvals(matrix)
    if np.max(np.real(eigenvalues)) >= 0.0:
        raise ValueError("subgenerator must be transient with negative spectral abscissa")
    return initial.copy(), matrix.copy(), np.maximum(exit_rates, 0.0)


def _matrix_exponential_inputs(
    initial_vector: ArrayLike,
    matrix: ArrayLike,
    exit_vector: ArrayLike | None,
    *,
    normalize: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    initial = _copy_finite_vector(initial_vector, "initial_vector")
    generator = _square_matrix(matrix, "matrix")
    if generator.shape[0] != initial.size:
        raise ValueError("initial_vector and matrix dimensions must match")
    if np.max(np.real(linalg.eigvals(generator))) >= 0.0:
        raise ValueError("matrix must have negative spectral abscissa")

    if exit_vector is None:
        exits = -generator @ np.ones(initial.size, dtype=float)
    else:
        exits = _copy_finite_vector(exit_vector, "exit_vector")
        if exits.shape != initial.shape:
            raise ValueError("exit_vector and initial_vector dimensions must match")

    total = float(initial @ linalg.solve(-generator, exits, assume_a="gen"))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("matrix-exponential representation must have positive total mass")
    if normalize:
        initial = initial / total
        total = 1.0
    elif not np.isclose(total, 1.0, rtol=1e-8, atol=1e-10):
        raise ValueError("matrix-exponential representation must integrate to one")
    return initial.copy(), generator.copy(), exits.copy(), total


def _sample_phase_type(
    initial: np.ndarray,
    subgenerator: np.ndarray,
    exit_rates: np.ndarray,
    rng: np.random.Generator,
    n: int,
) -> np.ndarray:
    size = _nonnegative_int(n)
    samples = np.zeros(size, dtype=float)
    rates = -np.diag(subgenerator)
    transition_rates = np.maximum(subgenerator.copy(), 0.0)
    np.fill_diagonal(transition_rates, 0.0)

    for sample_index in range(size):
        phase = int(rng.choice(initial.size, p=initial))
        elapsed = 0.0
        while True:
            rate = rates[phase]
            elapsed += float(rng.exponential(1.0 / rate))
            threshold = float(rng.random() * rate)
            cumulative = 0.0
            next_phase = -1
            for candidate, transition_rate in enumerate(transition_rates[phase]):
                cumulative += float(transition_rate)
                if threshold < cumulative:
                    next_phase = candidate
                    break
            if next_phase < 0:
                samples[sample_index] = elapsed
                break
            phase = next_phase
    return samples


@dataclass(frozen=True)
class ClaimDistribution:
    """Small distribution wrapper with the operations ruin formulas need.

    Parameters are intentionally explicit instead of relying on duck-typing a
    frozen SciPy distribution everywhere. This keeps custom distributions,
    empirical laws and mixtures on the same footing.
    """

    name: str
    mean_value: float
    variance_value: float | None
    sampler: RandomFunction
    cdf_function: ArrayFunction | None = None
    survival_function: ArrayFunction | None = None
    pdf_function: ArrayFunction | None = None
    mgf_function: MomentFunction | None = None
    laplace_function: MomentFunction | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        if not callable(self.sampler):
            raise TypeError("sampler must be callable")
        mean = float(self.mean_value)
        if np.isnan(mean) or mean < 0:
            raise ValueError("mean_value must be non-negative or infinity")
        object.__setattr__(self, "mean_value", mean)
        if self.variance_value is not None:
            variance = float(self.variance_value)
            if np.isnan(variance) or variance < 0:
                raise ValueError("variance_value must be non-negative, infinity, or None")
            object.__setattr__(self, "variance_value", variance)
        for attr in (
            "cdf_function",
            "survival_function",
            "pdf_function",
            "mgf_function",
            "laplace_function",
        ):
            function = getattr(self, attr)
            if function is not None and not callable(function):
                raise TypeError(f"{attr} must be callable or None")

    def sample(self, n: int = 1, rng: np.random.Generator | None = None) -> np.ndarray:
        """Draw ``n`` non-negative claim sizes."""

        size = _nonnegative_int(n)
        generator = np.random.default_rng() if rng is None else rng
        values = np.asarray(self.sampler(generator, size), dtype=float).reshape(-1)
        if values.size != size:
            raise ValueError(f"{self.name} sampler returned {values.size} values for n={size}")
        if np.any(~np.isfinite(values)):
            raise ValueError(f"{self.name} produced non-finite claim sizes")
        if np.any(values < 0):
            raise ValueError(f"{self.name} produced negative claim sizes")
        return values

    def mean(self) -> float:
        return float(self.mean_value)

    def variance(self) -> float | None:
        return None if self.variance_value is None else float(self.variance_value)

    def second_moment(self) -> float | None:
        if self.variance_value is None:
            return None
        return float(self.variance_value + self.mean_value**2)

    def cdf(self, x: ArrayLike) -> np.ndarray:
        if self.cdf_function is None:
            raise NotImplementedError(f"{self.name} does not provide a CDF")
        return self.cdf_function(x)

    def survival(self, x: ArrayLike) -> np.ndarray:
        if self.survival_function is not None:
            return self.survival_function(x)
        return 1.0 - self.cdf(x)

    def pdf(self, x: ArrayLike) -> np.ndarray:
        if self.pdf_function is None:
            raise NotImplementedError(f"{self.name} does not provide a density")
        return self.pdf_function(x)

    def mgf(self, t: float) -> float:
        if self.mgf_function is None:
            raise NotImplementedError(f"{self.name} does not provide a finite MGF")
        argument = _finite_float(t, "t")
        value = float(self.mgf_function(argument))
        if np.isnan(value):
            raise ValueError(f"{self.name} MGF returned NaN")
        return value

    def laplace(self, s: float) -> float:
        argument = _nonnegative_float(s, "s")
        if self.laplace_function is not None:
            value = float(self.laplace_function(argument))
            if np.isnan(value):
                raise ValueError(f"{self.name} Laplace transform returned NaN")
            return value
        return self.mgf(-argument)


def _scipy_claim(frozen, **parameters) -> ClaimDistribution:
    """Bind the same argument checks and tail-safe survival function to each SciPy law."""
    return ClaimDistribution(
        **parameters,
        cdf_function=lambda x: frozen.cdf(_as_float_array(x)),
        survival_function=lambda x: frozen.sf(_as_float_array(x)),
        pdf_function=lambda x: frozen.pdf(_as_float_array(x)),
    )


def exponential(rate: float) -> ClaimDistribution:
    """Exponential claim sizes with density ``rate * exp(-rate*x)``."""

    rate = _positive_float(rate, "rate")
    frozen = stats.expon(scale=1.0 / rate)

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        return rng.exponential(scale=1.0 / rate, size=n)

    return _scipy_claim(
        frozen,
        name="exponential",
        mean_value=1.0 / rate,
        variance_value=1.0 / rate**2,
        sampler=sampler,

        mgf_function=lambda t: rate / (rate - t) if t < rate else np.inf,
        laplace_function=lambda s: rate / (rate + s),
        metadata={"rate": float(rate)},
    )


def gamma(shape: float, rate: float | None = None, scale: float | None = None) -> ClaimDistribution:
    """Gamma claim sizes; pass either ``rate`` or ``scale``."""

    shape = _positive_float(shape, "shape")
    if (rate is None) == (scale is None):
        raise ValueError("pass exactly one of rate or scale")
    if rate is not None:
        scale_value = 1.0 / _positive_float(rate, "rate")
    else:
        scale_value = _positive_float(scale, "scale")
    frozen = stats.gamma(a=shape, scale=scale_value)

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        return rng.gamma(shape=shape, scale=scale_value, size=n)

    return _scipy_claim(
        frozen,
        name="gamma",
        mean_value=shape * scale_value,
        variance_value=shape * scale_value**2,
        sampler=sampler,

        mgf_function=lambda t: (1.0 - scale_value * t) ** (-shape)
        if t < 1.0 / scale_value
        else np.inf,
        laplace_function=lambda s: (1.0 + scale_value * s) ** (-shape),
        metadata={"shape": float(shape), "scale": scale_value},
    )


def _gamma_parameters(law: ClaimDistribution, scale: float = 1.0) -> tuple[float, float]:
    shape = float(law.metadata["shape"])
    if "scale" in law.metadata:
        return shape, scale * float(law.metadata["scale"])
    return shape, scale / float(law.metadata["rate"])


def erlang(shape: int, rate: float) -> ClaimDistribution:
    """Erlang claim sizes, a gamma law with integer shape."""

    shape_value = float(shape)
    if not np.isfinite(shape_value) or not shape_value.is_integer() or shape_value <= 0:
        raise ValueError("shape must be a positive integer")
    rate_value = _positive_float(rate, "rate")
    distribution = gamma(shape=int(shape_value), rate=rate_value)
    return ClaimDistribution(
        **{
            **distribution.__dict__,
            "name": "erlang",
            "metadata": {"shape": int(shape_value), "rate": rate_value},
        }
    )


def deterministic(value: float) -> ClaimDistribution:
    """Degenerate claim size equal to ``value``."""

    value = _nonnegative_float(value, "value")

    def sampler(_: np.random.Generator, n: int) -> np.ndarray:
        return np.full(n, value, dtype=float)

    return ClaimDistribution(
        name="deterministic",
        mean_value=float(value),
        variance_value=0.0,
        sampler=sampler,
        cdf_function=lambda x: (_as_float_array(x) >= value).astype(float),
        survival_function=lambda x: (_as_float_array(x) < value).astype(float),
        mgf_function=lambda t: float(np.exp(t * value)),
        laplace_function=lambda s: float(np.exp(-s * value)),
        metadata={"value": float(value)},
    )


def mixture_exponential(rates: ArrayLike, weights: ArrayLike | None = None) -> ClaimDistribution:
    """Hyperexponential mixture with component rates and probabilities."""

    rate_array = _copy_finite_vector(rates, "rates")
    if np.any(rate_array <= 0):
        raise ValueError("all rates must be positive")
    if weights is None:
        weight_array = np.full(rate_array.size, 1.0 / rate_array.size)
    else:
        weight_array = _copy_finite_vector(weights, "weights")
    if rate_array.shape != weight_array.shape:
        raise ValueError("rates and weights must have the same shape")
    total_weight = float(weight_array.sum())
    if np.any(weight_array < 0) or not np.isclose(total_weight, 1.0):
        raise ValueError("weights must be non-negative and sum to one")
    weight_array = weight_array / total_weight
    active = weight_array > 0.0
    active_rates = rate_array[active]
    active_weights = weight_array[active]

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        idx = rng.choice(rate_array.size, size=n, p=weight_array)
        return rng.exponential(scale=1.0 / rate_array[idx])

    def survival(x: ArrayLike) -> np.ndarray:
        arr = _as_float_array(x)
        clipped = np.maximum(arr, 0.0)
        values = np.sum(
            weight_array[:, None] * np.exp(-rate_array[:, None] * clipped.ravel()),
            axis=0,
        ).reshape(arr.shape)
        return np.where(arr < 0, 1.0, values)

    def pdf(x: ArrayLike) -> np.ndarray:
        arr = _as_float_array(x)
        flat = arr.ravel()
        density = np.zeros_like(flat, dtype=float)
        mask = flat >= 0
        if np.any(mask):
            density[mask] = np.sum(
                weight_array[:, None]
                * rate_array[:, None]
                * np.exp(-rate_array[:, None] * flat[mask]),
                axis=0,
            )
        return density.reshape(arr.shape)

    mean_value = float(np.sum(weight_array / rate_array))
    second = float(np.sum(weight_array * 2.0 / rate_array**2))
    return ClaimDistribution(
        name="mixture_exponential",
        mean_value=mean_value,
        variance_value=second - mean_value**2,
        sampler=sampler,
        cdf_function=lambda x: 1.0 - survival(x),
        survival_function=survival,
        pdf_function=pdf,
        mgf_function=lambda t: float(np.sum(active_weights * active_rates / (active_rates - t)))
        if t < float(active_rates.min())
        else np.inf,
        laplace_function=lambda s: float(np.sum(weight_array * rate_array / (rate_array + s))),
        metadata={"rates": rate_array.copy(), "weights": weight_array.copy()},
    )


def _matrix_kernel(
    x: ArrayLike, initial: np.ndarray, matrix: np.ndarray, vector: np.ndarray
) -> np.ndarray:
    """Evaluate alpha exp(T x) v on the finite non-negative part of an arbitrary grid."""
    values = _as_float_array(x)
    flat = values.ravel()
    result = np.zeros_like(flat)
    for i in np.flatnonzero(np.isfinite(flat) & (flat >= 0.0)):
        result[i] = initial @ linalg.expm(matrix * flat[i]) @ vector
    return result.reshape(values.shape)


class _MatrixLaw:
    """Common PH/ME kernels; only PH has a direct probabilistic sampler."""

    def __init__(self, initial, matrix, exits, tail):
        self.initial, self.matrix, self.exits, self.tail = initial, matrix, exits, tail
        self.spectral_bound = float(-np.max(np.real(linalg.eigvals(matrix))))
        first = linalg.solve(-matrix, tail, assume_a="gen")
        self.mean = float(initial @ first)
        second = float(2.0 * initial @ linalg.solve(-matrix, first, assume_a="gen"))
        self.variance = max(second - self.mean**2, 0.0)

    def survival(self, x: ArrayLike) -> np.ndarray:
        values = _matrix_kernel(x, self.initial, self.matrix, self.tail)
        return np.where(np.asarray(x, dtype=float) < 0.0, 1.0, np.clip(values, 0.0, 1.0))

    def cdf(self, x: ArrayLike) -> np.ndarray:
        return 1.0 - self.survival(x)

    def raw_pdf(self, x: ArrayLike) -> np.ndarray:
        return _matrix_kernel(x, self.initial, self.matrix, self.exits)

    def pdf(self, x: ArrayLike) -> np.ndarray:
        return np.maximum(self.raw_pdf(x), 0.0)

    def mgf(self, t: float) -> float:
        return np.inf if t >= self.spectral_bound else self.laplace(-t)

    def laplace(self, s: float) -> float:
        system = s * np.eye(self.initial.size) - self.matrix
        return float(self.initial @ linalg.solve(system, self.exits, assume_a="gen"))


def phase_type(initial_probabilities: ArrayLike, subgenerator: ArrayLike) -> ClaimDistribution:
    """Continuous phase-type severity distribution.

    ``initial_probabilities`` is the initial probability row vector and
    ``subgenerator`` is the transient Markov-chain generator ``T``. The density
    is ``alpha exp(T x) t`` with exit vector ``t = -T 1``.
    """

    initial, matrix, exit_rates = _phase_type_inputs(initial_probabilities, subgenerator)
    law = _MatrixLaw(initial, matrix, exit_rates, np.ones(initial.size))

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        return _sample_phase_type(initial, matrix, exit_rates, rng, n)

    return ClaimDistribution(
        name="phase_type",
        mean_value=law.mean,
        variance_value=law.variance,
        sampler=sampler,
        cdf_function=law.cdf,
        survival_function=law.survival,
        pdf_function=law.pdf,
        mgf_function=law.mgf,
        laplace_function=law.laplace,
        metadata={
            "initial_probabilities": initial.copy(),
            "subgenerator": matrix.copy(),
            "exit_rates": exit_rates.copy(),
            "spectral_bound": law.spectral_bound,
        },
    )


def matrix_exponential(
    initial_vector: ArrayLike,
    matrix: ArrayLike,
    exit_vector: ArrayLike | None = None,
    *,
    normalize: bool = True,
    validate_density: bool = True,
    grid_size: int = 129,
) -> ClaimDistribution:
    """Continuous matrix-exponential severity distribution.

    The representation has density ``alpha exp(T x) t``. Unlike phase-type
    laws, ``alpha``, ``T`` and ``t`` need not be Markovian; only stability and
    non-negative density/survival on the numerical validation grid are checked.
    Sampling is intentionally unavailable for general signed representations.
    """

    initial, generator, exits, mass = _matrix_exponential_inputs(
        initial_vector,
        matrix,
        exit_vector,
        normalize=normalize,
    )
    tail = linalg.solve(-generator, exits, assume_a="gen")
    law = _MatrixLaw(initial, generator, exits, tail)

    if validate_density:
        n_grid = _nonnegative_int(grid_size)
        if n_grid < 5:
            raise ValueError("grid_size must be at least five")
        upper = max(10.0 * law.mean, 10.0 / law.spectral_bound)
        grid = np.linspace(0.0, upper, n_grid)
        density_values = law.raw_pdf(grid)
        survival_values = law.survival(grid)
        if np.any(density_values < -1e-10):
            raise ValueError("matrix-exponential density is negative on the validation grid")
        if np.any(np.diff(survival_values) > 1e-8):
            raise ValueError("matrix-exponential survival is not decreasing on the grid")

    def sampler(_: np.random.Generator, __: int) -> np.ndarray:
        raise NotImplementedError("general matrix-exponential laws are not directly sampleable")

    return ClaimDistribution(
        name="matrix_exponential",
        mean_value=law.mean,
        variance_value=law.variance,
        sampler=sampler,
        cdf_function=law.cdf,
        survival_function=law.survival,
        pdf_function=law.pdf,
        mgf_function=law.mgf,
        laplace_function=law.laplace,
        metadata={
            "initial_vector": initial.copy(),
            "matrix": generator.copy(),
            "exit_vector": exits.copy(),
            "normalization_constant": mass,
            "spectral_bound": law.spectral_bound,
        },
    )


def pareto(shape: float, scale: float) -> ClaimDistribution:
    """Pareto type I severity with support ``[scale, infinity)``."""

    shape = _positive_float(shape, "shape")
    scale = _positive_float(scale, "scale")
    frozen = stats.pareto(b=shape, scale=scale)
    mean_value = np.inf if shape <= 1 else shape * scale / (shape - 1)
    variance = None if shape <= 2 else shape * scale**2 / ((shape - 1) ** 2 * (shape - 2))

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        return scale * (1.0 + rng.pareto(shape, size=n))

    return _scipy_claim(
        frozen,
        name="pareto",
        mean_value=float(mean_value),
        variance_value=None if variance is None else float(variance),
        sampler=sampler,

        mgf_function=None,
        laplace_function=None,
        metadata={"shape": float(shape), "scale": float(scale)},
    )


def lomax(shape: float, scale: float) -> ClaimDistribution:
    """Lomax severity with survival ``(1 + x / scale)**(-shape)``."""

    shape = _positive_float(shape, "shape")
    scale = _positive_float(scale, "scale")
    frozen = stats.lomax(c=shape, scale=scale)
    mean_value = np.inf if shape <= 1 else scale / (shape - 1)
    variance = None if shape <= 2 else shape * scale**2 / ((shape - 1) ** 2 * (shape - 2))

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        return scale * rng.pareto(shape, size=n)

    return _scipy_claim(
        frozen,
        name="lomax",
        mean_value=float(mean_value),
        variance_value=None if variance is None else float(variance),
        sampler=sampler,

        mgf_function=None,
        laplace_function=None,
        metadata={"shape": float(shape), "scale": float(scale)},
    )


def lognormal(meanlog: float, sdlog: float) -> ClaimDistribution:
    """Lognormal severity parameterized as in R by meanlog and sdlog."""

    meanlog = _finite_float(meanlog, "meanlog")
    sdlog = _positive_float(sdlog, "sdlog")
    frozen = stats.lognorm(s=sdlog, scale=np.exp(meanlog))
    mean_value = float(np.exp(meanlog + 0.5 * sdlog**2))
    variance = float((np.exp(sdlog**2) - 1.0) * np.exp(2.0 * meanlog + sdlog**2))

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        return rng.lognormal(mean=meanlog, sigma=sdlog, size=n)

    return _scipy_claim(
        frozen,
        name="lognormal",
        mean_value=mean_value,
        variance_value=variance,
        sampler=sampler,

        mgf_function=None,
        laplace_function=None,
        metadata={"meanlog": float(meanlog), "sdlog": float(sdlog)},
    )


def weibull(shape: float, scale: float) -> ClaimDistribution:
    """Weibull severity with CDF ``1 - exp(-(x / scale)**shape)``."""

    shape = _positive_float(shape, "shape")
    scale = _positive_float(scale, "scale")
    frozen = stats.weibull_min(c=shape, scale=scale)

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        return scale * rng.weibull(shape, size=n)

    def mgf(t):
        from scipy.integrate import quad
        if t == 0:
            return 1.0
        if shape == 1:
            return 1 / (1 - scale * t) if scale * t < 1 else np.inf
        if t > 0 and shape < 1:
            return np.inf
        # X = scale * E**(1/shape), E ~ Exp(1); center at the log-integrand mode.
        log_mode = shape / (shape - 1) * np.log(t * scale / shape) if t > 0 else -np.inf
        # At the mode, peak = (shape-1)*mode. Detect overflow before exponentiation.
        if t > 0 and log_mode + np.log(shape - 1) > np.log(700):
            return np.inf
        mode = np.exp(log_mode)
        peak = t * scale * mode ** (1 / shape) - mode
        if peak > 700:
            return np.inf
        def integrand(e):
            return np.exp(t * scale * e ** (1 / shape) - e - peak)
        integral = quad(integrand, 0, mode, epsabs=1e-11)[0] if mode else 0.0
        integral += quad(integrand, mode, np.inf, epsabs=1e-11, limit=200)[0]
        return float(np.exp(peak) * integral)

    return _scipy_claim(
        frozen,
        name="weibull",
        mean_value=float(frozen.mean()),
        variance_value=float(frozen.var()),
        sampler=sampler,

        mgf_function=mgf,
        laplace_function=None,
        metadata={"shape": float(shape), "scale": float(scale)},
    )


def empirical(data: ArrayLike) -> ClaimDistribution:
    """Empirical claim distribution with sampling from observed severities."""

    values = _copy_finite_vector(data, "data")
    if np.any(values < 0):
        raise ValueError("claim data must be non-negative")
    sorted_values = np.sort(values)

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        return rng.choice(values, size=n, replace=True)

    def cdf(x: ArrayLike) -> np.ndarray:
        arr = _as_float_array(x)
        return np.searchsorted(sorted_values, arr, side="right") / sorted_values.size

    return ClaimDistribution(
        name="empirical",
        mean_value=float(np.mean(values)),
        variance_value=float(np.var(values, ddof=0)),
        sampler=sampler,
        cdf_function=cdf,
        survival_function=lambda x: 1.0 - cdf(x),
        mgf_function=lambda t: float(np.mean(np.exp(t * values))),
        laplace_function=lambda s: float(np.mean(np.exp(-s * values))),
        metadata={"n": int(values.size), "values": values.copy()},
    )


def scipy_distribution(name: str, **params: Any) -> ClaimDistribution:
    """Wrap a non-negative SciPy continuous distribution by name."""

    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    try:
        rv = getattr(stats, name)
    except AttributeError as exc:
        raise ValueError(f"unknown SciPy distribution {name!r}") from exc
    frozen = rv(**params)
    support_low = float(frozen.support()[0])
    if np.isnan(support_low) or support_low < 0:
        raise ValueError("only non-negative distributions are valid claim severities")
    variance = float(frozen.var())

    def sampler(rng: np.random.Generator, n: int) -> np.ndarray:
        return frozen.rvs(size=n, random_state=rng)

    return _scipy_claim(
        frozen,
        name=name,
        mean_value=float(frozen.mean()),
        variance_value=None if np.isnan(variance) else variance,
        sampler=sampler,

        metadata=dict(params),
    )
