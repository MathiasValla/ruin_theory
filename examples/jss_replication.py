"""Standalone replication of all numerical tables and figures in the JSS draft.

Run: python examples/jss_replication.py. No external data or downloads.
Elapsed times are metadata, not exactly reproducible quantities.
"""

from importlib.metadata import version
from pathlib import Path
import platform
import time

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import scipy

from ruin_theory import (
    AnnualHeavyTailModel,
    INARByClaimModel,
    PreventionResponseCurve,
    adjustment_coefficient,
    compare_seasonal_prevention,
    deterministic,
    estimate_ruin_probability,
    exponential,
    finite_mean_iso_loss_ruin,
    finite_time_ruin_discrete,
    finite_time_ruin_exponential,
    limited_moment,
    panjer_recursion,
    pollaczek_khinchine_monte_carlo,
    simulate_annual_heavy_tail_ruin_times,
    simulate_inar_byclaim_terminal_reserves,
    stable_ruin_time_laplace,
    ultimate_ruin_exponential,
)
if __package__:
    from . import prevention_paper_reproductions as paper
    from . import reproduce_r_actuar_package as actuar
else:
    import prevention_paper_reproductions as paper
    import reproduce_r_actuar_package as actuar

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "jss"


def table(name, header, rows):
    lines = [
        "\\begin{tabular}{" + "r" * len(header) + "}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    lines += [" & ".join(row) + " \\\\" for row in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUTPUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "package_version": version("ruin-theory"),
        "seed": 20261007,
        "source_sha256": {
            str(p.relative_to(ROOT)): paper.file_hash(p)
            for p in sorted((ROOT / "src/ruin_theory").glob("*.py"))
        },
    }
    start = time.perf_counter()
    aggregate = panjer_recursion(
        [0.75, 0.25], "poisson", frequency_params={"lambda": 4.0}, max_aggregate=20
    )
    from scipy.stats import poisson

    assert np.max(np.abs(aggregate.pmf - poisson.pmf(aggregate.grid, 1.0))) < 1e-14
    aggregate_result = {
        "zero_probability": float(aggregate.pmf[0]),
        "cdf_at_two": float(aggregate.cdf(2)),
        "quantile_95": float(aggregate.quantile(0.95)),
        "computed_mass": aggregate.total_mass,
        "limited_exponential_mean": float(limited_moment(exponential(5), 0.4)),
    }
    reference = actuar.compute_actuar_tables()
    table(
        "actuar_table",
        ["Retention", "Published value", "Computed coefficient"],
        [
            [f"{a:.2f}", p, f"{r:.7f}"]
            for a, p, r in zip(
                reference.retention_alphas,
                ["0.1905", "0.1862", "0.1765", "0.1667"],
                reference.retention_coefficients,
            )
        ],
    )
    model = actuar.exponential_model()
    reserves = [0, 1, 2]
    exact = ultimate_ruin_exponential(model, u=np.array(reserves))
    pk = pollaczek_khinchine_monte_carlo(model, reserves, n_simulations=30000, seed=20261007)
    classical, rows = [], []
    for i, u in enumerate(reserves):
        finite = finite_time_ruin_exponential(model, u, 10)
        process = actuar.exponential_model(initial_capital=u)
        mc = estimate_ruin_probability(process, horizon=10, n_simulations=20000, seed=20261007 + i)
        pkse = float(paper.binomial_se(pk[i], 30000))
        rows.append(
            [
                str(u),
                f"{exact[i]:.7f}",
                f"{finite:.7f}",
                f"{mc.probability:.7f}",
                f"{mc.standard_error:.7f}",
                f"{pk[i]:.7f}",
                f"{pkse:.7f}",
            ]
        )
        classical.append(
            {
                "u": u,
                "ultimate_exact": float(exact[i]),
                "finite_exact": finite,
                "finite_mc": mc.probability,
                "finite_se": mc.standard_error,
                "pk_mc": float(pk[i]),
                "pk_se": pkse,
            }
        )
    assert abs(adjustment_coefficient(model) - 2) < 1e-8
    table(
        "classical_table",
        ["$u$", "$\\psi$", "$\\psi_{10}$", "Path MC", "MC SE", "PK MC", "MC SE"],
        rows,
    )
    lattice, timings, rows = [], {}, []
    for u in [0, 5, 10, 15, 20]:
        results = {}
        for method in ["seal", "picard-lefevre", "inventory"]:
            elapsed = []
            for _ in range(3):
                begin = time.perf_counter()
                value = finite_time_ruin_discrete(
                    [0, 1],
                    initial_capital=u,
                    premium_rate=1.25,
                    claim_arrival_rate=1,
                    horizon=10,
                    method=method,
                )
                elapsed.append(time.perf_counter() - begin)
            results[method] = value
            timings[f"{method}_u{u}"] = float(np.median(elapsed))
        error = max(abs(value - results["seal"]) for value in results.values())
        assert error < 1e-10
        rows.append([str(u), f"{results['seal']:.12g}", f"{error:.2g}"])
        lattice.append({"u": u, "results": results, "maximum_route_difference": error})
    table("lattice_table", ["$u$", "$\\psi_{10}(u)$", "Maximum difference"], rows)
    table(
        "timing_table",
        ["$u$", "Seal (ms)", "Picard--Lef\\`evre (ms)", "Inventory (ms)"],
        [
            [str(u)] + [f"{1000 * timings[f'{method}_u{u}']:.3f}"
                        for method in ["seal", "picard-lefevre", "inventory"]]
            for u in [0, 5, 10, 15, 20]
        ],
    )
    seasonal = paper.seasonal_cases(n_simulations=300)
    weights, rates, laws = paper.synthetic_season()
    curve = PreventionResponseCurve(shape=2)
    allocations = seasonal["allocations"]
    policies = {
        "Constant": np.full(12, 0.08),
        "Fixed-budget": np.array(allocations["exponential_rate_fixed"]["calendar"]),
        "Free-budget": np.array(allocations["exponential_rate_free"]["calendar"]),
    }
    compared = compare_seasonal_prevention(
        rates,
        laws,
        policies,
        response=curve,
        premium_rate=1.46,
        initial_capital=0.2,
        horizon=2,
        n_simulations=3000,
        seed=20261007,
        record_paths=1,
    )
    rows = []
    for i, (label, policy) in enumerate(policies.items()):
        spent, loss, outflow = paper.policy_metrics(weights, curve, policy)
        rows.append(
            [
                label,
                f"{spent:.6f}",
                f"{loss:.6f}",
                f"{outflow:.6f}",
                f"{compared.estimates[i].probability:.5f}",
                f"{compared.estimates[i].standard_error:.5f}",
                f"{compared.absolute_gains[i]:.5f}",
                f"{compared.gain_standard_errors[i]:.5f}",
            ]
        )
    table(
        "seasonal_table",
        ["Policy", "$B$", "$S$", "$B+S$", "$\\hat\\psi_2$", "MC SE", "Gain", "Paired SE"],
        rows,
    )
    plt.rcParams.update({"font.size": 10, "legend.fontsize": 9, "axes.labelsize": 10})
    fig = plt.figure(figsize=(6.2, 4.8), constrained_layout=True)
    layout = fig.add_gridspec(2, 2)
    loss_axis = fig.add_subplot(layout[0, 0])
    policy_axis = fig.add_subplot(layout[0, 1])
    path_axis = fig.add_subplot(layout[1, :])
    months = np.arange(1, 13)
    loss_axis.plot(months, weights, color="0.25", marker=".")
    for label, policy in policies.items():
        policy_axis.plot(months, policy, marker=".", label=label)
        times, values = compared.trajectories[label][0]
        path_axis.plot(times, values, label=label)
    loss_axis.set(xlabel="Month", ylabel="Expected loss per month")
    policy_axis.set(xlabel="Month", ylabel="Prevention rate per year")
    loss_axis.set_xticks([1, 4, 7, 10, 12])
    policy_axis.set_xticks([1, 4, 7, 10, 12])
    path_axis.set(xlabel="Time (years)", ylabel="Reserve")
    path_axis.axhline(0, color="0.4", linewidth=0.8)
    policy_axis.legend()
    path_axis.legend(ncol=3)
    fig.savefig(OUTPUT / "seasonal.png", dpi=200)
    plt.close(fig)
    rootrows = []
    for profile, result in seasonal["profile_roots"].items():
        for mesh in result["mesh"]:
            rootrows.append(
                [
                    profile,
                    str(mesh["intervals"]),
                    f"{result['closed_root']:.9f}",
                    f"{mesh['root']:.9f}",
                    f"{mesh['absolute_error']:.3g}",
                ]
            )
    table("root_table", ["Profile", "$m$", "Closed form", "Mesh root", "Error"], rootrows)
    annual = simulate_annual_heavy_tail_ruin_times(
        AnnualHeavyTailModel(), premium=50, n_simulations=2000, seed=20261007
    )
    s = np.array([0, 0.1, 0.5, 1, 2, 4])
    transform, transform_se = annual.empirical_laplace(s)
    finite = finite_mean_iso_loss_ruin(np.arange(0, 21), n_simulations=60000, seed=20261007)
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.0), constrained_layout=True)
    axes[0].plot(s, stable_ruin_time_laplace(s, 0.5), label="Stable limit")
    axes[0].errorbar(
        s,
        transform,
        yerr=1.96 * transform_se,
        fmt="o",
        label="Annual MC",
    )
    axes[0].set(xlabel="Laplace argument", ylabel="Transform")
    axes[0].legend()
    for label, p, se in zip(finite.labels, finite.probabilities, finite.standard_errors):
        axes[1].plot(finite.capital, p, label=label.replace("_", " "))
        axes[1].fill_between(finite.capital, p - 1.96 * se, p + 1.96 * se, alpha=0.15)
    axes[1].set(xlabel="Initial reserve", ylabel="Ultimate ruin probability")
    axes[1].legend()
    fig.savefig(OUTPUT / "heavy_tail.png", dpi=200)
    plt.close(fig)
    table(
        "heavy_table",
        ["$c$", "$b_c$", "Mean time", "MC SE", "Mean/$b_c$"],
        [
            [
                "50",
                f"{annual.asymptotic_mean:.4f}",
                f"{annual.mean:.4f}",
                f"{annual.standard_error:.4f}",
                f"{annual.mean_ratio:.5f}",
            ]
        ],
    )
    inar = INARByClaimModel(
        initial_capital=0,
        premium_per_period=37,
        primary_count_mean=10,
        initial_byclaim_mean=10,
        reproduction=0.1,
        primary_distribution=deterministic(2),
        byclaim_distribution=deterministic(3),
    )
    terminal = simulate_inar_byclaim_terminal_reserves(
        inar, periods=4, n_simulations=20000, seed=20261007
    )
    inar_result = {
        "counts": inar.expected_byclaim_counts(4).tolist(),
        "terminal_exact": inar.expected_terminal_reserve(4),
        "terminal_mc": float(terminal.mean()),
        "mc_se": float(terminal.std(ddof=1) / np.sqrt(terminal.size)),
    }
    table(
        "inar_table",
        ["Periods", "Exact reserve mean", "MC mean", "MC SE"],
        [
            [
                "4",
                f"{inar_result['terminal_exact']:.6f}",
                f"{inar_result['terminal_mc']:.6f}",
                f"{inar_result['mc_se']:.6f}",
            ]
        ],
    )
    output = {
        "metadata": metadata,
        "aggregate": aggregate_result,
        "actuar_retention_coefficients": reference.retention_coefficients.tolist(),
        "classical": classical,
        "lattice": lattice,
        "seasonal": seasonal,
        "paired_probabilities": [r.probability for r in compared.estimates],
        "annual": {
            "mean": annual.mean,
            "se": annual.standard_error,
            "scale": annual.asymptotic_mean,
        },
        "inar": inar_result,
        "median_runtime_seconds": timings,
        "total_runtime_seconds": time.perf_counter() - start,
    }
    paper.write_results(OUTPUT / "results.json", output)
    print(f"Replicated all draft tables and figures in {OUTPUT}")


if __name__ == "__main__":
    main()
