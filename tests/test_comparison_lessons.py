"""Cross-check the five B practicals against F, U and independent identities."""

import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.stats import binomtest

import ruin_theory as rt
from ruin_theory.lessons.__main__ import PORTS
from ruin_theory.lessons._comparison_text import COMPARISONS, VIEWS, position
from ruin_theory.lessons._comparisons import (
    bound_capital,
    coefficient,
    four_paths,
    grid,
    record_pairs,
    wilson,
)
from ruin_theory.lessons._foundations import ACTIVE, linked_unit, location
from ruin_theory.lessons._portfolio import benchmark, portfolio
from ruin_theory.lessons._ultimate import capital, mixture

ROOT = Path(__file__).resolve().parents[1]


def test_linked_comparisons():
    pytest.importorskip("shiny")
    assert [r.path for r in linked_unit(COMPARISONS).routes] == ["/"] + [
        f"/b0{i}" for i in range(1, 6)
    ]
    assert not ACTIVE.get()
    assert len(set(PORTS.values())) == len(PORTS)


@pytest.mark.parametrize("code", COMPARISONS)
def test_student_assets(code):
    key = code.lower()
    assert PORTS[code] == 8770 + int(code[-1])
    title = f"{code} · {COMPARISONS[code][0]}"
    (nb,) = (ROOT / "notebooks/validation").glob(f"{key}_*.ipynb")
    assert nb.name in location(code).read_text()
    cells = json.loads(nb.read_bytes())["cells"]
    assert cells[0]["source"][0].strip() == "# " + title
    assert not any(c.get("outputs") for c in cells)
    body = "".join("".join(c["source"]) for c in cells)
    assert all(c == "\n" or ord(c) >= 32 for c in body)
    assert "\nho" not in body and body.count("$") % 2 == 0
    for s in ("## Exercises", "## Worked solutions", "## Assessed case · Solution", "**Reading.**"):
        assert s in body
    if code != "B05":
        assert f"**Next · B0{int(code[-1]) + 1}" in body
    assert f'"notebooks/validation/{nb.name}"' in (ROOT / "pyproject.toml").read_text()
    assert f"{title}: labs/{key}.md" in (ROOT / "mkdocs.yml").read_text()
    assert (ROOT / f"docs/labs/{key}.md").read_text().startswith("# " + title)
    assert f":8776/{key}/" in (ROOT / "docs/ruin101.md").read_text()


@pytest.mark.parametrize(
    "mode,view", [(m, v) for views in VIEWS.values() for m, v in views.items()]
)
def test_comparison_grids(mode, view):
    g = grid(mode)
    assert np.all(np.diff(g.x) > 0)
    assert g.values.shape == (len(g.labels), len(g.x))
    assert all(len(s) == len(g.x) and np.isfinite(s).all() for s in g.columns().values())
    if g.unit == "prob":
        assert np.all((g.values >= 0) & (g.values <= 1))
    if g.limits:
        lo, hi = g.limits
        assert (
            np.all(0 <= lo)
            and np.all(lo <= g.values)
            and np.all(hi >= g.values)
            and np.all(hi <= 1)
        )
    _, low, high, step, default = view.slider
    assert low <= default <= high and (default - low) % step == 0
    assert len(view.options) == 4 and view.correct in range(4)
    for value in range(low, high + 1, step):
        pos = position(mode, value)
        assert np.min(abs(g.x - pos)) < 1e-10


@pytest.mark.parametrize("mode", [m for views in VIEWS.values() for m in views])
def test_comparison_charts(mode):
    pytest.importorskip("shiny")
    from ruin_theory.lessons._comparison_ui import draw, detail

    g = grid(mode)
    for i in (0, len(g.x) // 2, len(g.x) - 1):
        assert detail(mode, g, i)
        for compact in (True, False):
            doc = ElementTree.fromstring(draw(g, i, compact))
            assert doc.attrib["aria-label"].startswith(g.title)


def test_b01_moment_domains():
    assert coefficient() == pytest.approx(0.2)
    a, b = 2, 1 / 3
    r, s = sorted(np.roots([1, -(a + b - 0.8), a * b - 0.8 * (0.8 * b + 0.2 * a)]))
    assert 0 < r < b < s
    assert coefficient(True) == pytest.approx(r)
    for mode, root in [("root", 0.2), ("poles", r)]:
        g = grid(mode)
        delta = g.values[0] - g.values[1]
        assert delta[0] == 0 and delta[1] < 0 < delta[-1]
        assert abs(delta[np.argmin(abs(g.x - root))]) < 1e-10
    with pytest.raises(ValueError):
        rt.adjustment_coefficient(portfolio(), upper=0.1)
    assert grid("pareto").values[0, -1] > 10


def test_b02_same_ledger_as_u04():
    np.testing.assert_allclose(grid("risk").values[0], 0.8 * grid("risk").values[1])
    for q in range(1, 41):
        assert bound_capital(q) - capital(q) == pytest.approx(-np.log(0.8) / 0.2)
        u = bound_capital(q, 500)
        assert np.exp(-0.2 * u) <= q / 100 < np.exp(-0.2 * (u - 0.5))
    np.testing.assert_allclose(grid("blocks").values[:, 9], [10.5, 12])
    assert bound_capital(100) == 0
    with pytest.raises(ValueError):
        bound_capital(0)


def test_b03_two_rate_error():
    single = grid("single")
    np.testing.assert_allclose(*single.values, rtol=1e-8)
    g = grid("mixed")
    slow = coefficient(True)
    fast = 2 + 1 / 3 - 0.8 - slow
    # From the initial survival derivative, independent of the MGF derivative.
    b = (0.16 - 0.8 * slow) / (fast - slow)
    np.testing.assert_allclose(g.values[0] - g.values[1], b * np.exp(-fast * g.x), atol=2e-9)
    assert np.flatnonzero(grid("ratio").values[0] > 0.99)[0] == 16
    assert g.values[0, 105] == pytest.approx(
        rt.ultimate_ruin_hyperexponential(mixture(20), [10.5])[0]
    )


def test_b04_order_and_independent_marginals():
    sums = record_pairs()
    assert np.all(sums[0] <= sums[1])
    np.testing.assert_array_equal(sums[0] == 0, sums[1] == 0)
    assert abs(np.mean(sums[0] == 0) - 0.2) < 5 * np.sqrt(0.16 / 50000)
    y = grid("excess")
    for j, bills in enumerate(([1.0], [0.5, 1.5])):
        law = rt.empirical(bills)
        np.testing.assert_allclose(y.values[j], 1 - rt.limited_moment(law, y.x), atol=1e-13)
        m = rt.CramerLundbergProcess(
            initial_capital=3, premium_rate=1.25, claim_arrival_rate=1, claim_distribution=law
        )
        other = rt.pollaczek_khinchine_monte_carlo(m, [3], n_simulations=50000, seed=406 + j)[0]
        assert abs(grid("order").values[j, 30] - other) < 5 * np.sqrt(0.5 / 50000)
    assert np.all(grid("order").values[0] <= grid("order").values[1])


def test_b05_common_events_and_f08_reference():
    peak, tau = four_paths()
    np.testing.assert_array_equal(peak > 3, tau <= 10)
    r = grid("reserve")
    t = grid("years")
    np.testing.assert_array_equal(t.values[:, 10], r.values[:, 6])
    np.testing.assert_array_equal(grid("precision").values[:, -1], r.values[:, 6])
    assert np.all(np.diff(t.values) >= 0) and np.all(np.diff(r.values) <= 0)
    assert r.reference[6] == pytest.approx(benchmark(3))
    assert abs(r.values[0, 6] - benchmark(3)) < 5 * np.sqrt(0.25 / 20000)
    for reserve, sign in [(3, -1), (10.5, 1)]:
        gap = (peak[3] > reserve).astype(float) - (peak[0] > reserve)
        assert sign * gap.mean() > 5 * gap.std(ddof=1) / np.sqrt(len(gap))
    for k in (0, 1, 405, 1000):
        np.testing.assert_allclose(
            wilson(k / 1000, 1000), binomtest(k, 1000).proportion_ci(method="wilson"), atol=1e-14
        )


@pytest.mark.parametrize("sampler", [four_paths, record_pairs])
def test_seed_and_validation(sampler):
    for x, y in zip(sampler(32, 19), sampler(32, 19), strict=True):
        np.testing.assert_array_equal(x, y)
    for bad in (0, -1, 1.25, True):
        with pytest.raises(ValueError):
            sampler(bad)
