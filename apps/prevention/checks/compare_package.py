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
    print("All comparisons passed.")


if __name__ == "__main__":
    run()
