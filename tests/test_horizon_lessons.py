"""Teaching checks for H01–H07, with separate model and Monte Carlo tolerances."""

import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gammainc
from scipy.stats import poisson

import ruin_theory as rt
from ruin_theory.lessons import _horizons as h
from ruin_theory.lessons._horizon_text import HORIZONS, UNIT, VIEWS, DEFENCE
from ruin_theory.lessons._foundations import linked_unit, location
from ruin_theory.lessons.__main__ import PORTS


def test_horizon_routes():
    pytest.importorskip("shiny")
    assert len(set(PORTS.values())) == len(PORTS)
    assert [r.path for r in linked_unit(HORIZONS).routes] == ["/"] + [
        f"/h0{k}" for k in range(2, 7)
    ]


@pytest.mark.parametrize("code", UNIT)
def test_practicals(code):
    (f,) = (Path(__file__).parents[1] / "notebooks/validation").glob(code.lower() + "_*.ipynb")
    cells = json.loads(f.read_text())["cells"]
    assert not any(c.get("outputs") for c in cells)
    body = "".join("".join(c["source"]) for c in cells)
    assert body.count("$") % 2 == 0 and all(c == "\n" or ord(c) >= 32 for c in body)
    assert all(
        t in body
        for t in (
            UNIT[code][0],
            "Worked solutions",
            "## Assessed case · Solution"
            if code in ("H01", "H02", "H03", "H07")
            else "Doctoral extension",
            "Reading",
            "AI assistance",
        )
    )
    if code in HORIZONS:
        assert f.name in location(code).read_text()
        assert PORTS[code] == 8790 + int(code[-1])
    else:
        assert code not in PORTS


@pytest.mark.parametrize("code", HORIZONS)
def test_worksheets(code):
    pytest.importorskip("shiny")
    from ruin_theory.lessons._numeric_ui import check_number
    from ruin_theory.lessons._horizon_ui import plot

    for mode, c in VIEWS[code].items():
        _, lo, hi, step, start = c.slider
        vals = range(lo, hi + 1, step)
        g = h.grid(mode)
        assert len(g.x) == len(vals) and g.values.shape == (len(g.labels), len(g.x))
        assert np.isfinite(g.values).all() and mode in DEFENCE
        scale = 4 if mode == "cut" else 1000 if "(€)" in c.slider[0] else 1
        assert np.allclose(g.x, np.array(vals) / scale)
        for v in vals:
            result = h.target(mode, v)
            assert np.isfinite(result)
            assert check_number(f"{result:.3f}", result)
        for v in (lo, start, hi):
            html = str(plot(mode, v, g, vals.index(v)))
            assert html.count("<svg") == 2
            assert "nan" not in html.lower()
            for svg in html.split("<svg")[1:]:
                ElementTree.fromstring("<svg" + svg.split("</svg>")[0] + "</svg>")


@pytest.mark.parametrize("t", [0.1, 1, 2, 5, 10, 20])
def test_ballot_at_zero(t):
    n = np.arange(1, 100)
    z = 1.25 * t
    survival = np.exp(-t) + poisson.pmf(n, t) @ (gammainc(n, z) - n * gammainc(n + 1, z) / z)
    assert rt.finite_time_ruin_exponential(h.BASE, 0, t) == pytest.approx(1 - survival, abs=1e-10)
    scaled = rt.CramerLundbergProcess(
        initial_capital=6,
        premium_rate=2.5,
        claim_arrival_rate=1,
        claim_distribution=rt.exponential(0.5),
    )
    assert rt.finite_time_ruin_exponential(scaled, 6, t) == pytest.approx(h.risk(t), abs=1e-11)


def test_timing_and_censoring():
    assert (
        h.risk(0) == 0
        and h.risk(640) < h.risk(1280)
        and h.risk(1280) == pytest.approx(h.ULT, abs=1e-7)
    )
    a = h.grid("bins").values
    assert np.allclose(a[1].cumsum(), [h.risk(t) for t in range(1, 21)])
    assert np.allclose(a[0].cumsum(), [h.target("restricted", t) for t in range(1, 21)])
    assert np.allclose(
        1 - np.cumprod([1 - h.target("bins", t) for t in range(1, 21)]), a[1].cumsum()
    )
    assert np.all(np.diff(h.grid("timing").values[0]) >= 0)
    assert h.target("timing", 10) == pytest.approx(0.3475334949)
    assert np.isclose(quad(h.risk, 0, 10)[0] / h.risk(10), 10 - 3.5742499383)
    mean = (3 * h.life(0) - 4 * h.life(1e-6) + h.life(2e-6)) / (2e-6 * h.ULT)
    assert mean == pytest.approx(13.6, abs=1e-5)


def test_paired_crossings():
    rec, _ = h.cohort()
    ok = h.events(10)
    assert abs(ok.mean() - h.risk(10)) < 5 * np.sqrt(h.risk(10) * (1 - h.risk(10)) / h.N)
    d = rec.deficits_at_ruin[ok]
    assert np.allclose(rec.surplus_before_ruin[ok] + d, rec.claim_causing_ruin[ok])
    assert abs(d.mean() - 1) < 5 / np.sqrt(len(d))
    assert np.std(d, ddof=1) * 1000 / np.sqrt(ok.sum()) == pytest.approx(h.target("fatal", 10))
    assert np.isclose(h.target("excess", 1000), 2 / np.e)
    assert h.history(4.25).ruin_time == 1.5


@pytest.mark.parametrize("rate", [0, 0.01, 0.05, 0.1, 0.2])
def test_penalty(rate):
    g = h.transform(10, rate)
    assert 0 < g <= h.life(rate)
    assert h.life(rate) - g <= np.exp(-rate * 10) * (h.ULT - h.risk(10)) + 1e-12
    _, paths = h.cohort()
    for cap in [1.5, 3]:
        r = rt.gerber_shiu_from_paths(
            paths, horizon=10, discount_rate=rate, penalty=lambda b, d, cap=cap: min(d, cap)
        )
        assert np.isclose(r.estimate, h.penalty(10, rate, cap))
        assert abs(r.estimate - g * (1 - np.exp(-cap))) < 5 * r.standard_error
    assert h.transform(0, rate) == 0


@pytest.mark.parametrize("v", range(25))
def test_spells_and_area(v):
    u = v / 4
    # Positive parts at the start and end of the three post-payment segments.
    deficit = np.maximum([4.25 - u, 4.875 - u, 4.75 - u], 0)
    final = np.maximum(deficit - 1.25 * np.array([0.5, 2.5, 2]), 0)
    assert h.duration(u) == pytest.approx(sum(deficit - final) / 1.25)
    assert h.area(u) == pytest.approx(sum(deficit**2 - final**2) / 2.5)
    assert h.target("spells", v * 250) == pytest.approx((deficit[-1] - final[-1]) / 1.25)
    assert (
        0.5 * h.duration(u + 0.5) - 1e-10
        <= h.target("shortfall", 250 * v)
        <= 0.5 * h.duration(u) + 1e-10
    )
    assert h.target("budget", 250 * v) < 0
    assert h.target("exposure", 250 * v) == pytest.approx(20)


@pytest.mark.parametrize("k", range(1, 25))
def test_cutoff(k):
    t = k / 4
    assert h.duration(3, t) == pytest.approx(np.clip(t - 1, 0, 2) + np.clip(t - 4, 0, 1.4))
    assert h.target("cut", k) == pytest.approx(max(-h.history(3, t).terminal_reserve, 0) / 1.25)


def test_geometry():
    assert h.area() == pytest.approx(3.1)
    assert h.duration() == pytest.approx(3.4)
    assert h.slope(0.1) == pytest.approx(-3.4)
    assert np.isclose(h.target("slope", 500), -3)
    assert np.all(np.diff(h.grid("exposure").values[0]) <= 0)


def test_density_sign_normalisation_and_mc():
    u = np.array([0.0, 1.0, 3.0, 5.0])
    opts = dict(seed=715, n_simulations=10000)
    e = rt.estimate_finite_time_ruin_sensitivity_ibp(h.BASE, u, 2, **opts)
    given = rt.estimate_finite_time_ruin_sensitivity_ibp(
        h.BASE, u, 2, conditional_on_claim=True, **opts
    )
    assert np.allclose(e.density, given.density * (-np.expm1(-2)))
    assert np.allclose(e.derivative_ci_low, -e.ci_high)
    f = lambda x: rt.finite_time_ruin_exponential(h.BASE, x, 2, epsabs=1e-11)
    dt = 0.0001
    ref = np.array(
        [
            (f(x + dt) - f(x - dt)) / (2 * dt)
            if x
            else (-3 * f(0) + 4 * f(dt) - f(2 * dt)) / (2 * dt)
            for x in u
        ]
    )
    assert np.all(abs(e.ruin_probability_derivative - ref) < 5 * e.standard_error)
    assert 1 - f(0) > np.exp(-2)


@pytest.mark.parametrize(
    "fn,args",
    [
        (h.history, (-1,)),
        (h.history, (3, 0)),
        (h.history, (3, 7)),
        (h.slope, (0,)),
        (h.slope, (4,)),
        (h.transform, (2, -0.01)),
        (h.grid, ("unknown",)),
        (h.target, ("unknown", 1)),
    ],
)
def test_invalid(fn, args):
    with pytest.raises(ValueError):
        fn(*args)


@pytest.mark.parametrize("code", ["L01", "L02", "L03", "L04", "L05", *HORIZONS])
def test_numeric_bindings(code, monkeypatch):
    """Test the actual lesson bindings, including the two locations of target."""
    pytest.importorskip("shiny")
    from ruin_theory.lessons import _contract_ui, _horizon_ui

    module = _contract_ui if code.startswith("L") else _horizon_ui

    def inspect_lesson(key, notebook_path, *, unit, grid, target, **kwargs):
        assert key == code
        for mode, case in unit.VIEWS[key].items():
            assert grid(mode).x.size > 0
            assert np.isfinite(target(mode, case.slider[-1]))
        return True

    monkeypatch.setattr(module, "numeric_lesson", inspect_lesson)
    assert module.lesson(code, Path("example.ipynb"))
