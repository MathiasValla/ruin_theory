"""Reproduce selected examples from ``R_actuar_package.pdf``.

The examples below mirror the visible numerical outputs in the actuar note:

- ``adjCoef`` for exponential claim sizes and exponential waiting times;
- proportional reinsurance adjustment coefficients;
- ``ruin`` for exponential/exponential and hyperexponential/exponential models;
- Beekman's convolution/Panjer bounds for the Pareto example.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ruin_theory import (
    CramerLundbergProcess,
    adjustment_coefficient,
    discretize,
    discrete_pollaczek_khinchine_ultimate_ruin,
    exponential,
    heavy_tail_integrated_tail_asymptotic,
    lomax,
    mixture_exponential,
    ultimate_ruin_exponential,
    ultimate_ruin_hyperexponential,
)


def _print_vector(name: str, values: np.ndarray, digits: int = 4) -> None:
    print(f"{name}:")
    print(np.array2string(np.asarray(values), precision=digits, suppress_small=False))
    print()


@dataclass(frozen=True)
class ActuarTables:
    adjustment: float
    retention_alphas: np.ndarray
    retention_coefficients: np.ndarray
    surplus_grid: np.ndarray
    exponential_ruin: np.ndarray
    hyperexponential_ruin: np.ndarray
    beekman_grid: np.ndarray
    beekman_lower: np.ndarray
    beekman_upper: np.ndarray


def exponential_model(initial_capital=0.0):
    return CramerLundbergProcess(
        initial_capital=initial_capital,
        premium_rate=1.0,
        claim_arrival_rate=3.0,
        claim_distribution=exponential(rate=5.0),
    )


def hyper_model():
    return CramerLundbergProcess(
        premium_rate=1.0,
        claim_arrival_rate=3.0,
        claim_distribution=mixture_exponential(rates=[3.0, 7.0], weights=[0.5, 0.5]),
    )


def retention_coefficients(alphas):
    return np.array(
        [
            adjustment_coefficient(
                CramerLundbergProcess(
                    premium_rate=2.6 * alpha - 0.2,
                    claim_arrival_rate=2.0,
                    claim_distribution=exponential(rate=1.0 / alpha),
                )
            )
            for alpha in alphas
        ]
    )


def _equilibrium_law():
    return lomax(shape=4.0, scale=4.0)


def heavy_tail_approximation(u):
    model = CramerLundbergProcess(
        premium_rate=1.2, claim_arrival_rate=1.0, claim_distribution=lomax(shape=5.0, scale=4.0)
    )
    return heavy_tail_integrated_tail_asymptotic(
        model, u, integrated_tail_survival=_equilibrium_law().survival
    )


def compute_actuar_tables() -> ActuarTables:
    adjustment_model = CramerLundbergProcess(
        premium_rate=2.4,
        claim_arrival_rate=2.0,
        claim_distribution=exponential(rate=1.0),
    )
    adjustment = adjustment_coefficient(adjustment_model)

    alphas = np.array([0.75, 0.80, 0.90, 1.00])
    u = np.arange(11)
    # The equilibrium law for actuar's Lomax(5, 4) claims is Lomax(4, 4).
    equilibrium = _equilibrium_law()
    f_lower = discretize(equilibrium, from_=0.0, to=200.0, step=1.0, method="lower").pmf
    f_upper = discretize(equilibrium, from_=0.0, to=200.0, step=1.0, method="upper").pmf
    grid = np.arange(0, 55, 5)

    return ActuarTables(
        adjustment=adjustment,
        retention_alphas=alphas,
        retention_coefficients=retention_coefficients(alphas),
        surplus_grid=u,
        exponential_ruin=ultimate_ruin_exponential(exponential_model(), u),
        hyperexponential_ruin=ultimate_ruin_hyperexponential(hyper_model(), u),
        beekman_grid=grid,
        beekman_lower=discrete_pollaczek_khinchine_ultimate_ruin(
            f_upper,
            grid,
            step=1.0,
            rho=5.0 / 6.0,
        ),
        beekman_upper=discrete_pollaczek_khinchine_ultimate_ruin(
            f_lower,
            grid,
            step=1.0,
            rho=5.0 / 6.0,
        ),
    )


def main() -> None:
    tables = compute_actuar_tables()
    print(f"Adjustment coefficient: {tables.adjustment:.4f}")
    print()
    _print_vector("Proportional reinsurance coefficients", tables.retention_coefficients)
    _print_vector("Exponential/exponential ruin psi(0:10)", tables.exponential_ruin, 3)
    u = tables.surplus_grid
    gerber_formula = (24.0 * np.exp(-u) + np.exp(-6.0 * u)) / 35.0
    hyper_values = tables.hyperexponential_ruin
    _print_vector("Hyperexponential ruin psi(0:10)", hyper_values, 7)
    print(f"Matches (24 exp(-u) + exp(-6u))/35: {np.allclose(hyper_values, gerber_formula)}")
    print()
    print("Beekman/Panjer bounds from actuar Table:")
    print("u    lower       upper")
    for surplus, lower, upper in zip(
        tables.beekman_grid, tables.beekman_lower, tables.beekman_upper, strict=True
    ):
        print(f"{surplus:2d}  {lower:0.7f}  {upper:0.5f}")
    print()
    _print_vector(
        "Built-in heavy-tail asymptotic with custom equilibrium tail",
        heavy_tail_approximation(np.array([20.0, 50.0, 100.0])),
        7,
    )


if __name__ == "__main__":
    main()
