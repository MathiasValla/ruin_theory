"""Audit D against finite probability trees, cash identities and exact formulas."""

from itertools import product
import json
import math
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.stats import poisson

import ruin_theory as rt
from ruin_theory.lessons import _lattice as d
from ruin_theory.lessons._foundations import linked_unit, location
from ruin_theory.lessons._lattice_text import COMPANION, DEFENCE, UNIT, VIEWS, LATTICE, LEVEL, NAMES
from ruin_theory.lessons.__main__ import PORTS


def test_progression():
    assert list(LEVEL.values()) == ["M1"] * 6 + ["M2"] * 4 + ["PhD"]
    assert list(VIEWS) == list(LATTICE)
    assert set(COMPANION.values()) == set(UNIT) - set(LATTICE)
    assert len(set(PORTS.values())) == len(PORTS)
    pytest.importorskip("shiny")
    assert [r.path for r in linked_unit(LATTICE).routes] == ["/"] + [
        "/" + c.lower() for c in LATTICE
    ]


@pytest.mark.parametrize("code", UNIT)
def test_student_files(code):
    f = (
        Path(__file__).parents[1]
        / "notebooks/validation"
        / f"{code.lower()}_{NAMES[int(code[1:]) - 1]}.ipynb"
    )
    cells = json.loads(f.read_text())["cells"]
    assert not any(c.get("outputs") for c in cells)
    body = "".join("".join(c["source"]) for c in cells)
    assert all(
        t in body
        for t in (
            UNIT[code][0],
            "| " + LEVEL[code] + " |",
            "Worked solutions",
            "Reading",
            "AI assistance",
        )
    )
    assert body.count("**5.**") == 2 and body.count("$") % 2 == 0
    assert (code in PORTS) == (code in LATTICE)
    if code in LATTICE:
        assert f.name in location(code).read_text()


@pytest.mark.parametrize("key", d.CASES)
def test_experiments(key):
    g = d.grid(key)
    _, lo, hi, step, start = d.CASES[key].slider
    assert key in DEFENCE and np.all(g.x == np.arange(lo, hi + 1, step))
    assert np.isfinite(g.values).all() and g.values.shape == (len(g.labels), len(g.x))
    assert g.values.max() > 0
    for v in g.x:
        result = d.target(key, v)
        assert np.isfinite(result)
        assert abs(float(f"{result:.3f}") - result) < 0.000500001
    for bad in (lo - 1, hi + 1, True, lo + 0.5):
        with pytest.raises(ValueError):
            d.target(key, bad)
    pytest.importorskip("shiny")
    from ruin_theory.lessons._comparison_ui import draw

    for v in (lo, start, hi):
        for narrow in (True, False):
            svg = str(draw(g, (v - lo) // step, narrow))
            assert "nan" not in svg.lower()
            ElementTree.fromstring(svg)


def test_wrong_grid():
    with pytest.raises(ValueError):
        d.grid("missing")
    with pytest.raises(ValueError):
        d.target("capital", 1)


@pytest.mark.parametrize("n", range(1, 8))
def test_first_failure_and_discarded_states(n):
    hits = np.zeros(n)
    terminal = tie = repair = top = 0
    for x in product((0, 1, 3), repeat=n):
        w = math.prod(d.LAW[j] for j in x)
        r = 1 + np.arange(1, n + 1) - np.cumsum(x)
        terminal += w * (r[-1] < 0)
        tie += w * (r.min() == 0)
        bad = np.flatnonzero(r < 0)
        if bad.size:
            hits[bad[0]] += w
            repair += w * (bad[0] == n - 1 and r[-1] < -1)
        else:
            top += w * max(0, 2 - r[-1])
    assert np.allclose(hits, d.desk(n).ruin_time_probabilities)
    survived = 1 - hits.sum()
    assert d.target("tie", n) == pytest.approx(tie / survived)
    if n >= 2:
        assert d.grid("review").values[1, n - 2] == terminal
        assert d.target("review", n) == pytest.approx(hits[-1] / (survived + hits[-1]))
        assert d.target("resetfund", n) == pytest.approx(top / survived)
    if n >= 3:
        assert d.target("repair", n) == pytest.approx(repair)


@pytest.mark.parametrize("m", range(1, 17))
def test_integral_and_nested_brackets(m):
    lo, hi = d.enclosure(m, 1)
    l2, h2 = d.enclosure(m * 2, 1)
    assert lo <= l2 <= math.exp(-2.25) + 2.25 * math.exp(-3.5) <= h2 <= hi
    assert d.target("refine", m) == pytest.approx((hi - lo) / 2)
    for u in (0, 1.25, 3):
        l, h = d.enclosure(m, u)
        assert l <= d.target("benchmark", round(1000 * u)) <= h


@pytest.mark.parametrize("v", range(21))
def test_cash(v):
    a = 1 + v / 100
    mid = math.sqrt(a)
    assert d.target("accrue", v) == pytest.approx((a + mid - 2) * a + mid - 1.2)
    assert d.target("buffer", v) == pytest.approx(max(0, (0.2 - (a - 1) * a) / a**2))


@pytest.mark.parametrize("v", range(700, 1501, 50))
def test_root_and_bounded_stopping(v):
    c = v / 1000
    risk, b, r = d.weak(c, 1)
    assert risk == pytest.approx(0.352 if v < 1000 else 0.16)
    assert risk <= b
    if v <= 800:
        assert (r, b) == (0, 1)
    else:
        assert 0 < r <= math.log(1.5) + 1e-11
        moments = [0.6 * math.exp(-r * x) + 0.4 * math.exp(r * (2 - x)) for x in (c, 1)]
        assert abs(max(moments) - 1) < 1e-11
    floor = math.log(0.6 + 0.4 * math.exp(0.6)) / 0.3
    assert d.target("premium", v) == pytest.approx(sum(max(floor - x, 0) for x in (1, c, 1, 0.85)))


@pytest.mark.parametrize("v", range(0, 101, 5))
def test_joint(v):
    w = v / 100
    assert d.target("cluster", v) == pytest.approx(0.72 + 1.44 * w)
    assert d.target("spread", v) == pytest.approx(0.4 * (1 - w) + w / 6)
    assert d.exchange(w, True)[0] == pytest.approx(0.16 + 0.24 * w)


@pytest.mark.parametrize("t", range(2, 10))
def test_two_clocks(t):
    p, q = d.unit_claims(t, 1)
    j = np.arange(t)
    assert p == pytest.approx(1 - np.dot(1 - j / t, poisson.pmf(j, t)))
    assert q < p
    assert d.target("clock", t) == pytest.approx(1 - q / p)
    assert q == pytest.approx(
        rt.finite_time_ruin_discrete_inventory(
            [0, 1], inventory_times=j + 1, retained_counts=j + 2, claim_arrival_rate=1
        )
    )


@pytest.mark.parametrize("v", range(40, 161, 10))
def test_arrival_rates(v):
    rate = v / 100
    assert d.target("ballot", v) == pytest.approx(2 * rate / (1 + 2 * rate + 1.5 * rate**2))
    h = 1e-5
    assert d.target("slope", v) == pytest.approx(
        (d.pause(0.5, rate + h)[1] - d.pause(0.5, rate - h)[1]) / (2 * h)
    )
    for months in (0, 6, 12):
        delay = months / 12
        p, q = d.pause(delay, rate)
        factor = math.exp(-2.5 * rate)
        assert p == pytest.approx(1 - factor * (1 + 1.5 * rate), abs=2e-10)
        assert q - p == pytest.approx(delay * rate * factor, abs=2e-10)
        assert d.target("flat", months) == pytest.approx(
            d.pause(delay, 0.4)[1] - d.pause(delay, 0.4)[0], abs=2e-10
        )


def test_exact_low_degrees():
    opts = dict(
        boundary=lambda t: min(t, 1) + max(0, t - 1.5),
        horizon=3.75,
        claim_arrival_rate=1,
        return_result=True,
    )
    a = rt.finite_time_ruin_discrete_appell([0, 1], **opts)
    r = rt.finite_time_ruin_discrete_boundary_function([0, 1], **opts)
    np.testing.assert_allclose(a.appell_coefficients, [1, -1, -5 / 8, 7 / 6], atol=2e-9, rtol=0)
    np.testing.assert_allclose(a.state_probabilities, r.state_probabilities, atol=2e-10, rtol=0)
