"""Independent reference checks for Romain's first review."""

import math
import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from ruin_theory import (
    exponential, weibull, optimize_constant_prevention, optimize_two_claim_prevention,
    validate_prevention_response, ultimate_ruin_panjer, CramerLundbergProcess,
    mixture_exponential, ultimate_ruin_hyperexponential,
)


def test_certain_ruin_warns():
    with pytest.warns(UserWarning, match="ultimate ruin is certain"):
        result = optimize_constant_prevention(
            exponential(1), premium_rate=.5, frequency_function=lambda p: 1/(1+p)
        )
    assert result.adjustment_coefficient is None


def test_weibull_mgf():
    shape = 1.5
    scale = 10 / math.gamma(1 + 1/shape)
    law = weibull(shape, scale)
    for r in [-.1, 0, .01, .1]:
        reference = quad(lambda e: math.exp(r*scale*e**(1/shape)-e), 0, np.inf)[0]
        assert law.mgf(r) == pytest.approx(reference, rel=1e-8)
    assert weibull(.5, 1).mgf(.1) == np.inf
    result = optimize_constant_prevention(
        law, premium_rate=10, frequency_function=lambda p: 1/(1+p)
    )
    assert result.adjustment_coefficient > 0


def test_smooth_steep_response_has_no_c2_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(2):
            validate_prevention_response(lambda p: math.exp(-10*p), max_prevention=10)
    assert not caught


def test_exact_capital_objective_and_legacy_warning():
    amounts = []
    for u in [0, 1, 5, 20, 50]:
        def ruin(p):
            rate = .1 + .3*math.exp(-p)
            model = CramerLundbergProcess(
                premium_rate=10-p, claim_arrival_rate=2+rate,
                claim_distribution=mixture_exponential([1, .1], [2/(2+rate), rate/(2+rate)]),
            )
            return float(ultimate_ruin_hyperexponential(model, u))
        result = optimize_two_claim_prevention(
            exponential(1), exponential(.1), premium_rate=10, small_claim_arrival_rate=2,
            large_claim_frequency_function=lambda p: .1+.3*math.exp(-p),
            initial_capital=u, objective="ruin_probability", validate_response=False,
        )
        reference = minimize_scalar(ruin, bounds=(0,6), method="bounded").x
        assert result.amount == pytest.approx(reference, abs=1e-4)
        amounts.append(result.amount)
    assert np.all(np.diff(amounts) > 0)
    with pytest.warns(UserWarning, match="zero_surplus"):
        optimize_two_claim_prevention(
            exponential(1), exponential(.1), premium_rate=10, small_claim_arrival_rate=2,
            large_claim_frequency_function=lambda p: .1+.3*math.exp(-p),
            initial_capital=5,
        )


@pytest.mark.parametrize("premium,a", [(8,1),(12,1),(12,2),(15,1),(20,1)])
def test_near_pole_optimizer(premium, a):
    from decimal import Decimal as D, localcontext
    def reference(p):
        with localcontext() as ctx:
            ctx.prec = 70
            p = D(str(p))
            c, l1, l2 = D(premium)-p, D(".1"), D(a)*(-3*p).exp()
            b, d = c*6-(l1+l2)*5, c-l1-l2*5
            root = 2*d/(b+(b*b-20*c*d).sqrt())
            return float((1-5*root).ln())
    expected = minimize_scalar(reference, bounds=(1,premium-.2), method="bounded").x
    result = optimize_two_claim_prevention(
        exponential(1), exponential(.2), premium_rate=premium, small_claim_arrival_rate=.1,
        large_claim_frequency_function=lambda p: a*math.exp(-3*p),
        objective="adjustment_coefficient",
    )
    assert result.amount == pytest.approx(expected, abs=1e-4)


def test_panjer_accepts_optimized_mixture():
    result = optimize_two_claim_prevention(
        exponential(1), exponential(.5), premium_rate=10, small_claim_arrival_rate=2,
        large_claim_frequency_function=lambda p: .1+.3*np.exp(-p),
    )
    values = ultimate_ruin_panjer(result.model, [0,5,20], step=.02, max_value=20)
    assert np.all(np.isfinite(values))
    assert np.all(np.diff(values) <= 0)
