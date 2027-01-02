"""Cross-check the V lessons against independent first-step and renewal calculations."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.stats import gamma

import ruin_theory as rt
from ruin_theory.lessons import _dividend_cases as v
from ruin_theory.lessons._arrival_text import ARRIVALS
from ruin_theory.lessons._dividend_text import (
    DIVIDENDS,
    DEFENCE,
    LEVEL,
    UNIT,
    VIEWS,
    NAMES,
    PRACTICALS,
)
from ruin_theory.lessons._foundations import ACTIVE, linked_unit, location
from ruin_theory.lessons.__main__ import PORTS


def test_progression_and_shared_lesson():
    assert list(LEVEL.values()) == ["M2"] * 6 + ["PhD"]
    assert list(DIVIDENDS) == list(VIEWS) == ["V01", "V02", "V03", "V04", "V07"]
    assert set(DIVIDENDS) & set(ARRIVALS) == {"V02"}
    assert tuple(PRACTICALS["V04"]) == ("V05", "V06")
    assert len(set(PORTS.values())) == len(PORTS)
    assert set(DEFENCE) == set(v.CASES)
    pytest.importorskip("shiny")
    for group in [DIVIDENDS, ARRIVALS, DIVIDENDS]:
        routes = linked_unit(group).routes
        assert [r.path for r in routes] == ["/"] + ["/" + k.lower() for k in group]
        assert not ACTIVE.get()


@pytest.mark.parametrize("key", UNIT)
def test_student_copy(key):
    folder = Path(__file__).parents[1] / "notebooks/validation"
    name = f"{key.lower()}_{NAMES[key]}.ipynb"
    cells = json.loads((folder / name).read_text(encoding="utf-8"))["cells"]
    assert not any(c.get("outputs") for c in cells)
    body = "\n".join("".join(c["source"]) for c in cells)
    for token in [
        UNIT[key][0],
        LEVEL[key],
        "## Exercises",
        "## Worked solutions",
        "**Reading.**",
        "AI assistance",
    ]:
        assert token in body
    for part in body.split("## Exercises")[1].split("## Worked solutions"):
        assert all(f"\n{i}. " in part for i in range(1, 6))
    if key in DIVIDENDS:
        assert name in location(key).read_text(encoding="utf-8")
        for case in VIEWS[key].values():
            assert case.task in body
    if key == "V02":
        assert "V03" in body and "A06" in body


@pytest.mark.parametrize("mode", v.CASES)
def test_settings(mode):
    g = v.grid(mode)
    _, lo, hi, step, start = v.CASES[mode].slider
    assert np.array_equal(g.x, np.arange(lo, hi + 1, step))
    assert lo < start < hi
    assert np.isfinite(g.values).all() and g.values.shape == (2, len(g.x))
    assert np.all(g.values >= 0)
    if g.unit == "prob":
        assert np.all(g.values <= 1)
    for x in g.x:
        answer = v.target(mode, x)
        assert abs(float(f"{answer:.3f}") - answer) <= 0.000500001
    for invalid in [True, lo - 1, hi + 1, 0.5, math.inf] + ([lo + 1] if step > 1 else []):
        with pytest.raises(ValueError):
            v.target(mode, invalid)


def test_wrong_grid():
    with pytest.raises(ValueError):
        v.grid("unknown")
    with pytest.raises(ValueError):
        v.target("unknown", 1)


@pytest.mark.parametrize("rate", [0, 1, 5, 12])
def test_interest_by_quadrature(rate):
    d = rate / 100

    def kernel(x):
        return math.exp(-x + (1 / d - 1) * math.log1p(d * x / 1.25)) if d else math.exp(-0.2 * x)

    risk = quad(kernel, 1, np.inf)[0] / (1.25 + quad(kernel, 0, np.inf)[0])
    assert v.grid("force").values[0, rate] == pytest.approx(risk, abs=1e-11)
    assert 0.8 * math.exp(-0.2 * (1 + v.target("force", rate))) == pytest.approx(risk)


@pytest.mark.parametrize("months", [3, 12, 36])
def test_investment_path(months):
    t = months / 12
    value = math.exp(0.05 * t) + quad(lambda s: 1.25 * math.exp(0.05 * (t - s)), 0, t)[0]
    assert v.target("growth", months) == pytest.approx(value)


def test_maximum_and_conditional_hazard():
    eta = lambda x: 0.16 / (math.exp(0.2 * x) - 0.8)
    for euros, (s, finite) in zip(v.grid("defect").x, v.grid("defect").values.T, strict=True):
        x = euros / 1000
        assert s == pytest.approx(math.exp(-quad(eta, 0, x)[0]))
        assert finite == pytest.approx(s * math.exp(-0.2 * x))
        assert s * v.target("defect", euros) == pytest.approx(0.2)
    for euros, (p, pf) in zip(v.grid("hazard").x, v.grid("hazard").values.T, strict=True):
        x = euros / 1000
        integral = quad(eta, x, x + 1)[0]
        assert v.target("hazard", euros) == pytest.approx(integral)
        assert 1 - p == pytest.approx(math.exp(-integral))
        assert 1 - pf == pytest.approx(math.exp(-integral - 0.2))


def test_calendar_discount():
    for months in v.grid("delay").x:
        t = months / 12
        pv = quad(lambda s: 1.25 * math.exp(-0.05 * s), 1.6, t)[0]
        assert v.target("delay", months) == pytest.approx(1 - pv / (1.25 * (t - 1.6)))


def test_discounted_policy_by_renewal_at_barrier():
    # Keep the exponential claim convolution as a second state instead
    # of eliminating it to form the second-order ODE used in the lesson.
    h = solve_ivp(
        lambda t, y: [(1.05 * y[0] - y[1]) / 1.25, y[0] - y[1]],
        (0, 6),
        [1, 0],
        dense_output=True,
        rtol=1e-11,
        atol=1e-13,
    ).sol
    for euros, (total, first) in zip(v.grid("policy").x, v.grid("policy").values.T, strict=True):
        b = euros / 1000
        restart = quad(lambda y: math.exp(-y) * h(b - y)[0], 0, b)[0] / (1.05 * h(b)[0])
        assert first == pytest.approx(1.25 * h(1)[0] / (1.05 * h(b)[0]), rel=1e-9)
        assert v.target("policy", euros) == pytest.approx(restart, rel=1e-9)
        assert total == pytest.approx(first / (1 - restart), rel=1e-9)


def test_geometric_sum_inversion():
    h = (1 - 0.8 * np.exp(-0.2)) / (1 - 0.8 * np.exp(-0.6))
    beta = (1 - np.exp(-0.6)) / (1 - 0.8 * np.exp(-0.6))
    law = dict(hit_probability=h, continuation_probability=beta)
    x = np.linspace(0, 40, 161)
    cdf = rt.barrier_dividend_compound_geometric_cdf(
        x, **law, claim_arrival_rate=1, dividend_rate=1.25
    )
    for m in [1, 10, 41, 80]:
        p = rt.barrier_dividend_period_count_pmf(m, **law)
        partial = p[0] + p[1:] @ gamma.cdf(x, np.arange(1, m + 1)[:, None], scale=1.25)
        assert np.all(partial <= cdf + 2e-14)
        assert np.max(cdf - partial) <= h * beta**m + 2e-14
    assert h * beta**41 < 1e-4 < h * beta**40


def test_force_and_ledger():
    for rate, (cash, acc) in zip(v.grid("basis").x, v.grid("basis").values.T, strict=True):
        d = rate / 100
        assert cash == pytest.approx(1.25 + 3 * d)
        assert acc == pytest.approx(quad(lambda s: cash * math.exp((d - 1) * s), 0, np.inf)[0])
        assert v.target("basis", rate) == pytest.approx(d / (1 - d))


@pytest.mark.parametrize("euros", [1000, 2000, 3000, 5000])
def test_boundary_from_generator(euros):
    # The unnormalised survival scale is c + integral_0^x k(s) ds.
    k = lambda y: math.exp(-y) * (1 + 0.05 * y / 1.25) ** 19
    scale = lambda y: 1.25 + quad(k, 0, y)[0]
    b = euros / 1000
    cash, acc = v.grid("boundary").values[:, (euros - 1000) // 250]
    assert v.target("boundary", euros) == pytest.approx(k(b) / scale(b), abs=1e-10)
    assert cash == pytest.approx(scale(1) / k(b), abs=1e-10)
    assert acc == pytest.approx(cash / 0.95, abs=1e-10)


def test_first_visit_when_no_returns():
    kwargs = dict(
        hit_probability=1,
        continuation_probability=0,
        claim_arrival_rate=1,
        interest_force=0.05,
        dividend_rate=1.4,
    )
    assert rt.expected_cumulative_barrier_dividends(**kwargs) == pytest.approx(1.4 / 0.95)
    assert rt.expected_cumulative_barrier_dividends(**kwargs, convention="loisel") == 0
