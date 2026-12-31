"""Numerical, teaching and distribution checks across both units."""

import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

import ruin_theory as rt
from ruin_theory.lessons.__main__ import PORTS
from ruin_theory.lessons._foundations import ACTIVE, ULTIMATE, linked_unit, location
from ruin_theory.lessons._portfolio import benchmark, portfolio
from ruin_theory.lessons._ultimate import (
    BLOCKS,
    EXPERIMENTS,
    capital,
    decision,
    exact,
    horizons,
    mixture,
    partial,
    records,
    samples,
    tails,
    types,
)
from ruin_theory.lessons._ultimate_text import VIEWS

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("code", ULTIMATE)
def test_unit_assets(code):
    key = code.lower()
    title = ULTIMATE[code][0]
    assert list(ULTIMATE).index(code) + 8743 == PORTS[code]
    assert PORTS["ULTIMATE"] == 8748
    (nb,) = (ROOT / "notebooks/validation").glob(f"{key}_*.ipynb")
    assert nb.name in location(code).read_text()
    cells = json.loads(nb.read_bytes())["cells"]
    assert cells[0]["source"][0].strip() == f"# {code} · {title}"
    assert not any(c.get("outputs") for c in cells)
    body = "".join("".join(c["source"]) for c in cells)
    for section in ("## Exercises", "## Worked solutions", "**Reading.**"):
        assert section in body
    if code != "U05":
        assert f"**Next · U0{int(code[-1]) + 1}" in body
    doc = (ROOT / "docs/labs" / f"{key}.md").read_text()
    assert doc.startswith(f"# {code} · {title}") and f":{PORTS[code]}/" in doc
    assert f":8748/{key}/" in (ROOT / "docs/ruin101.md").read_text()
    assert f"{code} · {title}: labs/{key}.md" in (ROOT / "mkdocs.yml").read_text()
    assert f'"notebooks/validation/{nb.name}"' in (ROOT / "pyproject.toml").read_text()


def test_unit_loader():
    pytest.importorskip("shiny")
    assert [r.path for r in linked_unit(ULTIMATE).routes] == ["/"] + [
        f"/u0{i}" for i in range(1, 6)
    ]
    assert not ACTIVE.get()
    assert len(set(PORTS.values())) == len(PORTS)


@pytest.mark.parametrize("code,mode", [(code, m) for code in VIEWS for m in VIEWS[code]])
def test_all_slider_positions_and_accessible_figures(code, mode):
    _, lo, hi, step, default = VIEWS[code][mode].slider
    for v in range(lo, hi + 1, step):
        p = EXPERIMENTS[code](mode, v)
        assert np.all(np.diff(p.x) > 0)
        assert p.x[p.index] == pytest.approx(p.focus, abs=1e-14)
        assert p.index in p.rows
        for line in p.series:
            assert line.shape == p.x.shape and np.all(np.isfinite(line))
            if mode != "log":
                assert np.all((line >= 0) & (line <= 1 + 1e-14))
    pytest.importorskip("shiny")
    from ruin_theory.lessons._ultimate_ui import chart_svg

    for v in (lo, default, hi):
        p = EXPERIMENTS[code](mode, v)
        for compact in (True, False):
            svg = ElementTree.fromstring(chart_svg(p, compact=compact))
            assert p.title in svg.attrib["aria-label"]
            assert p.x_label in "".join(svg.itertext())


def test_ordinary_and_integrated():
    p = tails("bills", 500)
    np.testing.assert_array_equal(p.series[0][[0, 50, 100, 150]], [1, 0.5, 0.5, 0])
    np.testing.assert_array_equal(p.series[1][[0, 50, 100, 150]], [1, 0.5, 0.25, 0])
    np.testing.assert_allclose(*tails("memory", 1000).series)
    p = tails("pareto", 1000)
    np.testing.assert_allclose(
        p.series[1], np.where(p.x < 1 / 3, 1 - p.x, (2 / 3) / np.sqrt(np.maximum(1, 3 * p.x)))
    )


def test_geometric_sum_certificate():
    p = records("count", 4)
    np.testing.assert_allclose(np.cumsum(p.series[0]) + p.series[1], 1)
    target = 0.8 * np.exp(-0.6)
    for n in range(41):
        lo, hi = partial(n)
        assert lo <= target + 1e-14 and hi >= target - 1e-14
        assert hi - lo == pytest.approx(0.8 ** (n + 1), abs=1e-14)
    assert partial(0) == (0, 0.8)
    assert partial(4)[0] == pytest.approx(0.12981281057963373)
    assert partial(40)[0] == pytest.approx(0.4389429706355584)


def test_samples_and_horizons():
    u, by_ten, unlimited = samples()
    assert by_ten[3] == 588 / 2000
    for estimate, truth, n in [
        (by_ten, np.array([benchmark(i) for i in u]), 2000),
        (unlimited, 0.8 * np.exp(-0.2 * u), 20000),
    ]:
        assert np.all(abs(estimate - truth) < 5 * np.sqrt(truth * (1 - truth) / n))
    t, y = horizons()
    assert y[0] == 0 and y[10] == pytest.approx(benchmark(3))
    assert np.all(np.diff(y) > 0) and y[-1] < unlimited[3] + 0.01
    p = exact("years", 10)
    assert np.all(p.series[0] < p.series[1])
    p = exact("log", 3000)
    np.testing.assert_allclose(p.series[0], np.log(0.8) - 0.2 * p.x)
    np.testing.assert_allclose(p.series[1], -0.2 * p.x)
    assert np.exp(p.series[0][p.index]) == pytest.approx(
        rt.ultimate_ruin_exponential(portfolio(), 3)
    )


@pytest.mark.parametrize("target", range(1, 91))
def test_grid_minimality(target):
    q = target / 100
    raw = capital(target)
    assert raw == pytest.approx(max(0, 5 * np.log(0.8 / q)), abs=1e-13)
    for mode, block in BLOCKS.items():
        p = decision(mode, target)
        assert p.series[0][p.index] <= q + 1e-14
        if block:
            assert p.focus * 1000 / block == pytest.approx(round(p.focus * 1000 / block))
            if p.index:
                assert p.series[0][p.index - 1] > q
        assert (p.focus == 0) == (target >= 80)
    assert capital(target, 100) <= capital(target, 500)


@pytest.mark.parametrize("share", range(5, 51, 5))
def test_mixture_by_independent_quadratic(share):
    model = mixture(share)
    assert model.claim_distribution.mean() == pytest.approx(1)
    assert rt.safety_loading(model) == pytest.approx(0.25)
    p = share / 100
    a, b = 2, 2 * p / (1 + p)
    h = types("heights", share)
    np.testing.assert_allclose(
        h.series[1], (1 - p) / 2 * np.exp(-a * h.x) + (1 + p) / 2 * np.exp(-b * h.x)
    )
    plot = types("ruin", share)
    r, s = sorted(np.roots([1, -(a + b - 0.8), 0.2 * a * b]))
    A = (0.8 * s - 0.16) / (s - r)
    np.testing.assert_allclose(
        plot.series[1], A * np.exp(-r * plot.x) + (0.8 - A) * np.exp(-s * plot.x), atol=1e-11
    )
    assert plot.focus == capital(10, 500) == 10.5
    assert plot.series[0][plot.index] < 0.1 < plot.series[1][plot.index]
    if share == 20:
        assert plot.series[1][plot.index] == pytest.approx(0.278624760517116)


@pytest.mark.parametrize(
    "f,args",
    [
        (capital, (0,)),
        (capital, (101,)),
        (capital, (10, -1)),
        (capital, (True,)),
        (mixture, (0,)),
        (mixture, (55,)),
        (partial, (-1,)),
        (partial, (4.1,)),
        (tails, ("memory", -1)),
        (exact, ("risk", 22000)),
        (records, ("paths", 7)),
    ],
)
def test_bad_controls(f, args):
    with pytest.raises(ValueError):
        f(*args)
