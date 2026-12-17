"""Check an installation without development tools, notebooks or a display."""

from importlib.metadata import version
import math
import platform

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt

from ruin_theory import (
    CramerLundbergProcess,
    adjustment_coefficient,
    estimate_ruin_probability,
    exponential,
    finite_time_ruin_exponential,
    ultimate_ruin_exponential,
)


def main() -> None:
    print(f"Python {platform.python_version()}")
    for name in ("ruin-theory", "numpy", "scipy", "matplotlib"):
        print(f"{name} {version(name)}")

    model = CramerLundbergProcess(
        initial_capital=1.0,
        premium_rate=1.0,
        claim_arrival_rate=3.0,
        claim_distribution=exponential(rate=5.0),
    )
    coefficient = adjustment_coefficient(model)
    capitals = np.array([0.0, 1.0, 2.0])
    probabilities = ultimate_ruin_exponential(model, u=capitals)
    np.testing.assert_allclose(coefficient, 2.0, rtol=1e-8)
    np.testing.assert_allclose(probabilities, 0.6 * np.exp(-2 * capitals), rtol=1e-8)

    finite = float(finite_time_ruin_exponential(model, u=1.0, horizon=10.0))
    estimate = estimate_ruin_probability(
        model, horizon=10.0, n_simulations=2000, seed=123,
    )
    tolerance = 6 * math.sqrt(finite * (1 - finite) / 2000) + 1 / 2000
    if not 0 <= finite <= float(probabilities[1]) <= 1:
        raise RuntimeError("Invalid finite/ultimate ruin probabilities")
    if abs(estimate.probability - finite) > tolerance:
        raise RuntimeError("Simulation differs unexpectedly from the finite-time formula")

    figure, axis = plt.subplots()
    axis.plot(capitals, probabilities)
    figure.canvas.draw()
    plt.close(figure)
    print(f"Adjustment coefficient: {coefficient:.6f}")
    print(f"Ultimate ruin at u=1: {float(probabilities[1]):.7f}")
    print("INSTALLATION OK")


if __name__ == "__main__":
    main()
