"""Optional replication against an installed ruin_theory. See SCIENTIFIC_NOTES.md."""

import sys
import math
import warnings
from pathlib import Path
import numpy as np
import ruin_theory as rt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model as m  # noqa: E402


def check(label, actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)
    print(label, actual)


def single(freq, c=1.25, mu=1, **kw):
    return rt.optimize_constant_prevention(
        rt.exponential(1 / mu), premium_rate=c, frequency_function=freq, **kw
    ).amount


def run():
    freq = rt.frequency_function_from_response(
        1.0, lambda p: math.exp(-p), max_prevention=1.0
    )
    check("P01", single(freq, max_prevention=1), 0.25)
    check(
        "P01 Figure 1",
        single(lambda p: 0.25 * (1 + math.exp(-p)), 10, 10),
        1.9526514534,
    )
    check("P02 smooth", single(lambda p: math.exp(-0.2 * p), 10), 5.0)
    check("P02 cap", single(lambda p: math.exp(-0.2 * p), 10, max_prevention=4), 4.0)
    for h, amount in [(3, 8), (7, 0)]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check(
                f"P02 threshold {h}",
                single(
                    lambda p: math.exp(-0.5 * max(0, p - h)), 10, activation_threshold=h
                ),
                amount,
            )
        assert any(issubclass(w.category, rt.PreventionResponseWarning) for w in caught)
    for n in (9, 257):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rt.validate_prevention_response(
                lambda p: math.exp(-p) * (1 + 0.006 * math.sin(16 * math.pi * p)),
                max_prevention=1.0,
                grid_size=n,
            )
        flagged = any(
            issubclass(w.category, rt.PreventionResponseWarning) for w in caught
        )
        print("P02", n, "warning", flagged)
        assert flagged == (n == 257)

    def rate(p):
        return math.exp(-2 * p)

    check("P03 loading", single(rate, max_prevention=0.85), 0.75)
    for T in (1, 10):
        check(
            f"P03 drift T={T}",
            rt.optimize_expected_surplus_prevention(
                rt.exponential(1),
                premium_rate=1.25,
                frequency_function=rate,
                horizon=T,
                initial_capital=3,
                max_prevention=0.85,
            ).amount,
            math.log(2) / 2,
        )
    for a in (1.2, 2.0):

        def large(p, a=a):
            return 0.2 * math.exp(-a * p)

        params = dict(
            premium_rate=1.25,
            small_claim_arrival_rate=0.8,
            large_claim_frequency_function=large,
        )
        assert rt.two_claim_prevention_useful_at_zero(
            **params, small_claim_mean=0.5, large_claim_mean=3
        ) == (a > 4 / 3)
        for obj, target in [
            ("zero_surplus", m.loading_choice(a)),
            ("adjustment_coefficient", m.coefficient_choice(a)),
        ]:
            result = rt.optimize_two_claim_prevention(
                rt.exponential(2),
                rt.exponential(1 / 3),
                **params,
                max_prevention=0.5,
                objective=obj,
            )
            check(f"P04 a={a} {obj}", result.amount, target)
        u = np.array([0.0, 0.1, 1, 3, 10, 30])
        for p in (0.0, *m.choices(3, a), 0.5):
            total = 0.8 + large(p)
            process = rt.CramerLundbergProcess(
                premium_rate=1.25 - p,
                claim_arrival_rate=total,
                claim_distribution=rt.mixture_exponential(
                    [2, 1 / 3], [0.8 / total, large(p) / total]
                ),
            )
            np.testing.assert_allclose(
                rt.ultimate_ruin_hyperexponential(process, u),
                m.ruin(m.two(p, a), u),
                atol=1e-10,
                rtol=0,
            )
    import decisions as d

    u = np.arange(201) / 10
    q = rt.finite_mean_iso_loss_ruin(
        u,
        heavy_frequency=0.5,
        light_frequency=0.5,
        mu=1,
        beta=2.5,
        premium=1.25,
        removed_loss=0.16,
        prevention_cost=0.08,
        mechanism="frequency",
        n_simulations=d.N,
        seed=d.SEED,
    )
    np.testing.assert_allclose(q.probabilities, d.risk(u), rtol=0, atol=1e-14)
    print("P05 three policies at 201 reserves agree with package sampling")

    def opt(**kw):
        return rt.optimize_seasonal_prevention(
            [0.8, 0.2],
            durations=[0.5, 0.5],
            response=rt.PreventionResponseCurve(),
            max_prevention=1,
            **kw,
        )

    for lag in (0, 1):
        p = opt(budget=0.25, lag_steps=lag)
        np.testing.assert_allclose(p.amounts, [0, 0.5] if lag else [0.5, 0], atol=1e-10)
        np.testing.assert_allclose(p.effective_amounts, [0.5, 0], atol=1e-10)
        check(
            "P06/P08 minimum annual claims in euros",
            p.controlled_loss * 1000,
            sum(d.calendar(250)),
        )
    for cap in (None, 0.0, 0.1, 0.25, 0.4, 0.5):
        p = opt(budget_ceiling=cap)
        paid = min(d.FREE, cap * 1000 if cap is not None else np.inf)
        np.testing.assert_allclose(p.amounts, [paid / 500, 0], atol=1e-10)
        check(
            "P07 annual outflow in euros", p.total_outflow * 1000, paid + d.spend(paid)
        )
    q = rt.optimize_seasonal_prevention(
        [0.8, 0.2],
        durations=[0.5, 0.5],
        response=rt.PreventionResponseCurve(shape=2),
        max_prevention=0.5,
        budget_convention="amount",
    )
    np.testing.assert_allclose(q.amounts, [d.FREE / 1000, 0], atol=1e-10)
    import advanced as a

    # Fresh independent simulations, with dependence retained within each policy pair.
    for phase in (0, 1):
        eq, opt, g, se = a.trials()[1 + phase]
        result = rt.compare_seasonal_prevention(
            [1.6, 0.4],
            [rt.exponential(1), rt.exponential(1)],
            {"equal": [0.25, 0.25], "P06": [0.5, 0]},
            response=lambda p: math.exp(-p),
            premium_rate=1.25,
            initial_capital=1,
            horizon=1,
            durations=[0.5, 0.5],
            starting_phase=phase / 2,
            n_simulations=20_000,
            seed=1909 + phase,
        )
        for actual, expected in zip(
            result.ruined.mean(axis=1), [eq[40], opt[40]], strict=True
        ):
            assert abs(actual - expected) < 5 * math.sqrt(
                expected * (1 - expected) * (1 / 20_000 + 1 / 200_000)
            )
        assert abs(result.absolute_gains[1] - g[40]) < 5 * math.hypot(
            result.gain_standard_errors[1], se[40]
        )
        print("P09 phase", phase, "independent paired gain", result.absolute_gains[1])
    opt = rt.optimize_seasonal_lundberg(
        [1.6, 0.4],
        [rt.exponential(1 / 0.75), rt.exponential(0.5)],
        response=rt.PreventionResponseCurve(),
        premium_rate=1.25,
        max_prevention=1,
        durations=[0.5, 0.5],
        budget=0.25,
    )
    check(
        "P10 root maximizer in euros", opt.allocation.amounts[0] * 500, a.root_policy()
    )
    np.testing.assert_allclose(
        opt.coefficient, a.annual(a.root_policy())[1], atol=1e-10, rtol=0
    )
    # The package's base durations must sum to one. Change the time unit to two years.
    # A numerical rate doubles, so the rate cap doubles and response coefficient halves.
    for step in (100, 50, 25, 5, 1):
        result = rt.optimize_dynamic_prevention_calendar(
            np.array(a.WEIGHTS) / 1000,
            initial_budget=0.5,
            max_prevention=2,
            effectiveness=0.5,
            durations=[0.25] * 4,
            budget_grid_size=500 // step + 1,
        )
        _, V, take = a.backward(step)
        np.testing.assert_allclose(result.value_function * 1000, V, atol=1e-8, rtol=0)
        np.testing.assert_allclose(
            result.amounts * 250, a.schedule(take), atol=1e-8, rtol=0
        )
        print("P11 step", step, "expected cost", 1000 * result.controlled_pressure)
    for k in (1, 0.5):
        h = rt.optimize_heavy_tail_prevention_calendar(
            [0.12, 0.08],
            tail_index=0.5,
            annual_budget=0.25,
            max_prevention=1,
            frequency_effectiveness=float(k == 1),
            severity_effectiveness=float(k == 0.5),
            durations=[0.5, 0.5],
            annual_capacity=25.25,
        )
        C, T, H = a.heavy(a.tail_choice(k), k)
        np.testing.assert_allclose(
            [
                500 * h.calendar.amounts[0],
                h.calendar.controlled_pressure,
                h.expected_time_to_ruin_asymptotic,
            ],
            [a.tail_choice(k), C, T],
            atol=1e-7,
            rtol=0,
        )
        jump = rt.heavy_tail_one_big_jump_ruin_probability(
            h.calendar,
            tail_index=0.5,
            initial_capital=100,
            annual_capacity=25.25,
            horizon=1,
        )
        np.testing.assert_allclose(jump, H, atol=1e-12, rtol=0)
        print("P12 effectiveness", k, "C, scale, heuristic", C, T, H)
    for name, value in [("frequency", 1.5625), ("heavy_severity", 1.25)]:
        check(
            "P12 common response",
            rt.infinite_mean_prevention_multiplier(0.2, 0.5, mechanism=name),
            value,
        )
    print("All comparisons passed.")


if __name__ == "__main__":
    run()
