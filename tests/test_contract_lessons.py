"""Independent finite laws, financial boundaries and app calculations for L."""

from itertools import product
from pathlib import Path
from xml.etree import ElementTree
import json

import numpy as np
import pytest
from scipy.stats import binom, nbinom, poisson

from ruin_theory.lessons.__main__ import PORTS
from ruin_theory.lessons._contract_text import CONTRACTS, UNIT, VIEWS, target
from ruin_theory.lessons._contracts import annual, grid, payments, price, stress, treaty
from ruin_theory.lessons._foundations import linked_unit, location

YEARS = np.array(list(product([0, 0, 0.5, 1.5], repeat=4)))
S = YEARS.sum(axis=1)


def test_navigation():
    pytest.importorskip("shiny")
    assert len(set(PORTS.values())) == len(PORTS)
    assert [r.path for r in linked_unit(CONTRACTS).routes] == ["/"] + [
        f"/l0{i}" for i in range(1, 6)
    ]


@pytest.mark.parametrize("code", UNIT)
def test_student_work(code):
    (path,) = (Path(__file__).parents[1] / "notebooks/validation").glob(code.lower() + "_*.ipynb")
    if code in CONTRACTS:
        assert path.name in location(code).read_text()
    else:
        assert code not in PORTS
    cells = json.loads(path.read_text())["cells"]
    assert not any(c.get("outputs") for c in cells)
    body = "".join("".join(c["source"]) for c in cells)
    assert all(c == "\n" or ord(c) >= 32 for c in body)
    assert body.count("$") % 2 == 0
    assert all(
        t in body
        for t in (
            UNIT[code][0],
            "Worked solutions",
            "## Assessed case · Solution"
            if code in ("L01", "L02", "L03")
            else "Doctoral extension",
            "Reading",
            "AI assistance",
        )
    )


@pytest.mark.parametrize("code", CONTRACTS)
def test_views(code):
    pytest.importorskip("shiny")
    from ruin_theory.lessons._comparison_ui import draw
    from ruin_theory.lessons._contract_ui import check_number

    for mode, case in VIEWS[code].items():
        _, lo, hi, step, start = case.slider
        g = grid(mode)
        vals = range(lo, hi + 1, step)
        assert np.allclose(g.x, np.array(vals) / (1000 if "(€1,000)" in g.x_label else 1))
        assert np.isfinite(g.values).all() and len(g.labels) == len(g.values)
        assert len(g.columns()) == 1 + len(g.labels)
        for v in vals:
            result = target(mode, v)
            assert np.isfinite(result)
            assert check_number(f"{result:.3f}", result)
            assert not check_number(str(result + 1), result)
        for compact in (True, False):
            svg = draw(g, vals.index(start), compact)
            ElementTree.fromstring(svg)
            assert "nan" not in svg.lower()


def test_input_validation():
    pytest.importorskip("shiny")
    from ruin_theory.lessons._contract_ui import check_number

    for value in ("nan", "inf", "-Inf", "", "1.0.5"):
        assert check_number(value, 0) is None
    assert check_number(" 1,20 ", 1.2)


@pytest.mark.parametrize("model,law", list(enumerate([binom(4, 0.5), poisson(2), nbinom(2, 0.5)])))
def test_pmf_by_conditioning(model, law):
    # Every claim costs at least half a unit, so 12 is an exact count cutoff at 6.
    expected = np.zeros(13)
    for n in range(13):
        for j in range(n + 1):
            if n + 2 * j <= 12:
                expected[n + 2 * j] += law.pmf(n) * binom.pmf(j, n, 0.5)
    assert np.allclose(annual(model).pmf, expected)
    assert np.allclose(grid("tails").values[model], 1 - np.cumsum(expected))
    if model:
        with pytest.raises(ValueError):
            annual(model).tail_value_at_risk(0.95)


def test_tail_budgets():
    for alpha in range(80, 100):
        q = annual().ppf(alpha / 100)
        fraction = target("quantile", alpha)
        assert 0 <= fraction <= 1
        tail = (S > q) + fraction * (S == q)
        assert tail.mean() == pytest.approx(1 - alpha / 100)
        assert np.average(S, weights=tail) == pytest.approx(
            annual().tail_value_at_risk(alpha / 100)
        )
    assert target("quantile", 95) == pytest.approx(0.975)
    assert stress(304).ppf(0.95) == 4.5
    assert stress(305).ppf(0.95) == 5
    for bp in range(0, 401, 10):
        slope = (
            stress(bp + 1).tail_value_at_risk(0.95) - stress(bp).tail_value_at_risk(0.95)
        ) * 1000
        assert target("shock", bp) == pytest.approx(slope)


def test_payments():
    assert np.allclose(payments(), [0, 0, 0, 0.5, 1, 1.5])
    assert np.allclose(payments(franchise=True), [0, 0, 0, 1.5, 1.5, 1.5])
    assert target("inflation", 100) == pytest.approx(2020 / 6)
    assert target("deductible", 1000) == pytest.approx(1 / 3)
    assert target("limit", 1000) == pytest.approx(1 / 6)


@pytest.mark.parametrize("q", range(0, 91, 5))
def test_lecture_equations(q):
    d, m, r, s = treaty(q)
    share = q / 100
    c = 2 * (1 - share)
    bills = np.array([1.0, 2.0])
    assert np.maximum(bills - d, 0).mean() == pytest.approx(1.5 * share)
    assert c - np.minimum(bills, d).mean() == pytest.approx(m)
    assert r * (1 - share) == pytest.approx(0.3253522010369847)
    assert s >= r - 1e-10
    assert np.expm1(s * np.minimum(bills, d)).mean() == pytest.approx(c * s)
    assert np.expm1(r * np.minimum(bills, d)).mean() == pytest.approx((c - target("rates", q)) * r)


def test_no_rate():
    for eta in [5 / 9, 0.65]:
        assert treaty(60, eta)[2:] == (None, None)
    assert target("rates", 40) * 1000 == pytest.approx(39.8401116)


@pytest.mark.parametrize("v", range(0, 6001, 250))
def test_global_local(v):
    d = v / 1000
    global_pay = np.maximum(S - d, 0)
    local_pay = np.maximum(YEARS - d, 0).sum(axis=1)
    assert np.all(global_pay >= local_pay)
    assert np.allclose(price(d), [global_pay.mean(), local_pay.mean()])
    matched = target("annual", v)
    assert matched >= d and np.isclose(np.maximum(S - matched, 0).mean(), local_pay.mean())
    assert target("slope", v) == pytest.approx(4 * np.mean(S == d))
    assert target("objective", v) == pytest.approx(1 - 20 * np.mean(S > d))


@pytest.mark.parametrize(
    "fn,args",
    [
        (stress, (-1,)),
        (stress, (626,)),
        (treaty, (91,)),
        (treaty, (40, np.nan)),
        (payments, (1, 0)),
        (annual, (3,)),
        (price, (-1,)),
        (grid, ("bad",)),
        (target, ("bad", 0)),
    ],
)
def test_invalid(fn, args):
    with pytest.raises(ValueError):
        fn(*args)
