"""F03. Check strict tails, matched means, quantile ranks and notebook replay."""

import json
from math import exp, inf, sqrt
from pathlib import Path

import numpy as np
import pytest

from apps.f03.severity import (
    INITIAL_SEED,
    LAWS,
    SCALE,
    SIZE,
    Sample,
    experiment,
    probability_above,
    quantiles,
)


def test_same_mean_and_different_second_moments():
    a, b = experiment(INITIAL_SEED)
    assert a.law.mean() == b.law.mean() == 1000
    np.testing.assert_allclose([a.moment(1)[0], b.moment(1)[0]], 1000, rtol=1e-14)
    assert a.moment(2)[0] == pytest.approx(2_000_000)
    assert b.moment(2)[0] == inf
    for sample in (a, b):
        for r in (1, 2):
            assert sample.moment(r)[1] == pytest.approx(np.mean(sample.values**r))
    assert np.isfinite(b.moment(2)[1])
    assert b.values.min() >= SCALE


def test_strict_tail_with_observations_on_the_boundary():
    s = Sample(LAWS[0], np.array([4800, 2000, 800, 400]))
    assert s.above(2000) == 1
    assert s.percentile(75) == 2000
    assert probability_above(0) == (1, 1)
    assert probability_above(SCALE)[1] == 1
    assert probability_above(SCALE / 2)[1] == 1
    for x in (449.9327691715, 3547.1242329721):
        a, b = probability_above(x)
        assert a == pytest.approx(b, abs=1e-12)


def test_seeded_record_and_order_reversal():
    a, b = experiment(103)
    assert [a.above(x) for x in (2000, 6000)] == [1341, 26]
    assert [b.above(x) for x in (2000, 6000)] == [670, 120]
    assert max(a.values[:100]) < 6000 and max(b.values[:100]) < 6000
    assert np.round(quantiles(0.95)).tolist() == [2996, 2456]
    assert np.round(quantiles(0.99)).tolist() == [4605, 7181]
    for x in range(500, 8001, 500):
        p, q = probability_above(x)
        assert p == pytest.approx(exp(-x / 1000))
        assert q == pytest.approx((1000 / (3 * x)) ** 1.5)
        assert (p > q) == (x <= 3500)
        # Indicators are bounded even when the claim amount has infinite variance.
        for sample, prob in ((a, p), (b, q)):
            assert abs(sample.above(x) - SIZE * prob) <= 6 * sqrt(SIZE * prob * (1 - prob))


def test_quantiles_invert_both_laws_and_use_the_sample_left_inverse():
    samples = experiment(INITIAL_SEED)
    for level in range(90, 100):
        p = level / 100
        amounts = quantiles(p)
        assert (amounts[0] > amounts[1]) == (level <= 97)
        for sample, amount in zip(samples, amounts):
            assert sample.law.survival(amount) == pytest.approx(1 - p)
            assert sample.percentile(level) == np.sort(sample.values)[level * 100 - 1]
    extreme = np.nextafter(1.0, 0.0)
    for law, x in zip(LAWS, quantiles(extreme)):
        assert law.survival(x) == pytest.approx(1 - extreme, rel=1e-12, abs=0)


def test_notebook_replays_the_app_without_shiny():
    path = Path(__file__).resolve().parents[1] / "notebooks/validation/f03_claim_distribution.ipynb"
    scope = {}
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), path.name, "exec"), scope)
        if "samples" in scope:
            break
    for seed in [103, 104]:
        notebook = scope["samples"] if seed == 103 else scope["draw_claims"](seed)
        for sample, values in zip(experiment(seed), notebook):
            np.testing.assert_array_equal(sample.values, values)


@pytest.mark.parametrize("bad", [True, -1, "10", np.nan, np.inf, None])
def test_bad_inputs(bad):
    for method in (probability_above, quantiles, experiment):
        with pytest.raises(ValueError):
            method(bad)


def test_noninteger_seed_and_quantile_endpoints():
    with pytest.raises(ValueError):
        experiment(1.5)
    for p in (0, 1, 1.1):
        with pytest.raises(ValueError):
            quantiles(p)
