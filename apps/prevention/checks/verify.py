"""Portable deterministic checks. Run with python checks/verify.py."""

from pathlib import Path
import math
import csv
import io
import sys
import unittest
from xml.etree import ElementTree
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize_scalar, brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import advanced  # noqa: E402
import decisions as d  # noqa: E402
import model as m  # noqa: E402
from teaching import experiment, curve, grid_csv, SLIDERS, VIEWS  # noqa: E402


def matrix_tail(p, a, u):
    """Geometric restart after an equilibrium phase. See P04 Part II."""
    rates = np.array([2.0, 1 / 3])
    mass = np.array([0.4, 0.6 * math.exp(-a * p)])
    beta = mass / mass.sum()
    rho = mass.sum() / (1.25 - p)
    T = -np.diag(rates) + rho * np.outer(rates, beta)
    return rho * beta @ expm(T * u) @ np.ones(2)


class Prevention(unittest.TestCase):
    def test_p01(self):
        points = m.one([0, 0.25, 1], a=1)
        np.testing.assert_allclose(m.ruin(points, 0), [0.8, math.exp(-0.25), 1])
        self.assertTrue(np.isnan(points["kappa"][-1]))
        self.assertGreater(points["rho"][-1], 1)
        self.assertEqual(m.ruin(m.one(1, a=1), 10), 1)
        self.assertAlmostEqual(
            brentq(lambda p: m.one(p, a=1)["drift"], 0, 1), 0.801217973515
        )
        p = brentq(lambda p: 9 - p - math.exp(p), 0, 4)
        rho = 2.5 * (1 + math.exp(-p)) / (10 - p)
        survival = 1 - rho * np.exp(-(1 - rho) * np.array([0, 10, 15]) / 10)
        np.testing.assert_allclose(
            survival, [0.64525665455, 0.81392721713, 0.86523809218], atol=1e-10, rtol=0
        )

    def test_p02(self):
        for h, cap, answer in [
            (0.2, 0.3, 0),
            (0.2, 0.4, 0.4),
            (0.4, 0.75, 0),
            (0, 0.75, 0.75),
            (0.2, 0.1, 0),
        ]:
            self.assertEqual(m.threshold_choice(cap, h), answer)
        self.assertEqual(m.ruin(m.one(0.25, 0.4), 1), 1)
        for n in (9, 257):
            p = np.linspace(0, 1, n)
            f = np.exp(-p) * (1 + 0.006 * np.sin(16 * np.pi * p))
            self.assertTrue(np.all(np.diff(f) < 0))
            self.assertEqual(np.min(np.diff(f, n=2)) < -1e-8, n == 257)

    def test_p03(self):
        for name, sign, expected in [("drift", -1, math.log(2) / 2), ("rho", 1, 0.75)]:
            opt = minimize_scalar(
                lambda z: sign * m.one(z)[name],
                method="bounded",
                bounds=(0, 0.85),
                options={"xatol": 1e-12},
            )
            self.assertTrue(opt.success)
            self.assertAlmostEqual(opt.x, expected, places=7)
        np.testing.assert_allclose(
            m.ruin(m.one([math.log(2) / 2, 0.75]), 3),
            [0.144968177054, 0.084748107907],
            atol=1e-11,
            rtol=0,
        )

    def test_p04_phases(self):
        self.assertEqual(m.loading_choice(4 / 3), 0.0)
        self.assertGreater(m.loading_choice(4 / 3 + 1e-5), 0.0)
        for a in [1.2, 4 / 3, 1.5, 2.0, 3.0]:
            for p in np.linspace(0, 0.5, 11):
                row = m.two(p, a)
                k = row["kappa"]
                self.assertTrue(0 < k < 1 / 3 < row["fast"] < 2)
                self.assertTrue(0 < row["A"] < row["rho"] < 1)
                self.assertAlmostEqual(
                    0.8 / (2 - k) + row["large"] / (1 / 3 - k), 1.25 - p, places=12
                )
                for u in [0, 0.5, 3, 10, 30]:
                    self.assertAlmostEqual(
                        matrix_tail(p, a, u), m.ruin(row, u), places=12
                    )
                self.assertTrue(np.isfinite(m.log_ruin(row, 10000)))

    def test_p04_policy(self):
        for u in [0, 0.1, 1, 3, 10, 30]:
            z = m.fixed_choice(u)
            opt = minimize_scalar(
                lambda p: matrix_tail(p, 2, u),
                bounds=(0, 0.5),
                method="bounded",
                options={"xatol": 1e-12},
            )
            self.assertTrue(opt.success)
            self.assertAlmostEqual(z, opt.x, delta=2e-7)
            self.assertAlmostEqual(z, m.fixed_choice(u, n=5000), delta=1e-7)
        np.testing.assert_allclose(
            m.choices(3), [0.226089213, 0.30695308, 0.323578807], atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(
            m.ruin(m.two(m.choices(3)), 3),
            [0.46205080534, 0.45425400986, 0.45461330922],
            atol=1e-10,
            rtol=0,
        )

    def test_bad_inputs(self):
        for f, args in [
            (m.one, (-1,)),
            (m.two, (0.501,)),
            (m.two, (0, np.nan)),
            (m.fixed_choice, (-1,)),
            (m.fixed_choice, (1, 2, 1)),
            (m.threshold_choice, (0.8, 0.1)),
            (m.one, (np.inf,)),
        ]:
            with self.assertRaises(ValueError):
                f(*args)

    def test_views(self):
        count = 0
        for code, views in VIEWS.items():
            if code > "P04":
                continue
            for mode, *_ in views:
                _, lo, hi, step, _ = SLIDERS[code]
                values = range(lo, hi + 1, step)
                if (code, mode) == ("P04", "rho"):
                    values = np.arange(12, 31) / 10
                for v in values:
                    d = experiment(code, mode, v)
                    count += 1
                    self.assertTrue(np.all(np.isfinite(d["y"])))
                    self.assertTrue(
                        np.all((d["row"]["psi"] >= 0) & (d["row"]["psi"] <= 1))
                    )
                    self.assertTrue(np.all(np.diff(d["x"]) > 0))
                    if mode == "regret":
                        self.assertGreaterEqual(d["y"].min(), -1e-8)
                    if v in [values[0], values[len(values) // 2], values[-1]]:
                        for compact in (True, False):
                            ElementTree.fromstring(curve(d, compact=compact))
                        rows = list(csv.DictReader(io.StringIO(grid_csv(d))))
                        np.testing.assert_array_equal(
                            [float(r["plotted_value"]) for r in rows], d["y"]
                        )
                        self.assertEqual(
                            sum(
                                r["markers"].count("|") + bool(r["markers"])
                                for r in rows
                            ),
                            len(d["marks"]),
                        )
        self.assertEqual(count, 642)


class Decisions(unittest.TestCase):
    def test_p05_counts_and_transform(self):
        from scipy.integrate import quad

        # The model implies a transform for every positive s, independent of simulation.
        for maximum, (h, light, premium) in zip(
            d.sample(),
            [(0.5, 0.5, 1.25), (0.34, 0.5, 1.17), (0.5, 0.34, 1.17)],
            strict=True,
        ):
            rho = (h + light) / premium
            self.assertLess(
                abs(np.mean(maximum > 0) - rho), 5 * math.sqrt(rho * (1 - rho) / d.N)
            )
            for s in [0.25, 1.0, 2.0]:
                phi = quad(
                    lambda x: math.exp(-s * x) * (1 + x / 1.5) ** -2.5,
                    0,
                    np.inf,
                    epsabs=1e-12,
                )[0]
                mix = (h * phi + light / (1 + s)) / (h + light)
                expected = (1 - rho) / (1 - rho * mix)
                y = np.exp(-s * maximum)
                self.assertLess(
                    abs(y.mean() - expected), 5 * y.std(ddof=1) / math.sqrt(d.N)
                )
        np.testing.assert_array_equal(d.risk(3), [0.49212, 0.35522, 0.3769])
        self.assertTrue(np.all(np.diff(d.risk(np.arange(201) / 10), axis=1) <= 0))

    def test_p06_fixed(self):
        x = np.linspace(0, 250, 1001)
        a, b = d.calendar(x)
        self.assertTrue(np.all(a > b))
        self.assertTrue(np.all(np.diff(a + b) < 0))
        self.assertAlmostEqual(sum(d.calendar(125)), 778.800783071405)
        self.assertAlmostEqual(sum(d.calendar(250)), 685.224527770107)

    def test_p07_free_and_caps(self):
        from scipy.optimize import minimize

        for cap in [10, 100, 235, 250, 400, 500]:
            opt = minimize(
                lambda q: 0.5 * sum(q) + np.array([0.8, 0.2]) @ np.exp(-q),
                [0.0, 0.0],
                bounds=[(0, 1)] * 2,
                method="SLSQP",
                constraints={
                    "type": "ineq",
                    "fun": lambda q: cap / 1000 - sum(q) * 0.5,
                },
                options={"ftol": 1e-13},
            )
            self.assertTrue(opt.success)
            np.testing.assert_allclose(
                opt.x, [min(cap, d.FREE) / 500, 0], atol=1e-6, rtol=0
            )
        self.assertAlmostEqual(d.spend(d.FREE), 700.0)
        self.assertAlmostEqual(d.spend(250), sum(d.calendar(250)))

    def test_p08_delayed(self):
        x = np.arange(251)
        a, b = d.calendar(x, 1)
        np.testing.assert_allclose(a + b, sum(d.calendar(250 - x)))
        self.assertEqual(np.argmin(a + b), 0)
        self.assertEqual(np.argmin(b + 800), 250)
        self.assertEqual(np.argmin(2 * b + 800 + a), 0)
        grid = experiment("P08", "cash", 250)["cols"]
        self.assertEqual(grid["first_margin"][-1], -425)
        np.testing.assert_allclose(
            grid["first_margin"] + grid["second_margin"], 1000 - grid["lagged_loss"]
        )

    def test_domain(self):
        for f, args in [
            (d.risk, (-1,)),
            (d.calendar, (251,)),
            (d.spend, (501,)),
            (d.calendar, (1, 2)),
            (d.calendar, (np.nan,)),
            (d.experiment, ("P06", "parts", -5)),
            (d.experiment, ("P07", "parts", 0)),
        ]:
            with self.assertRaises(ValueError):
                f(*args)

    def test_every_new_view(self):
        count = 0
        for code, (_, lo, hi, step, default) in d.SETTINGS.items():
            for mode, *_ in VIEWS[code]:
                for v in range(lo, hi + 1, step):
                    data = experiment(code, mode, v)
                    count += 1
                    self.assertTrue(np.all(np.diff(data["x"]) > 0))
                    self.assertTrue(v in data["x"])
                    for y in data["lines"].values():
                        self.assertTrue(np.all(np.isfinite(y)))
                    if v in (lo, default, hi):
                        for compact in [True, False]:
                            ElementTree.fromstring(curve(data, compact=compact))
                        rows = list(csv.DictReader(io.StringIO(grid_csv(data))))
                        self.assertEqual(sum(int(r["selected"]) for r in rows), 1)
                        for name, y in data["lines"].items():
                            np.testing.assert_array_equal(
                                [float(r[name]) for r in rows], y
                            )
        self.assertEqual(count, 732)


class FinalLessons(unittest.TestCase):
    def test_p09_strict_pairing(self):
        y = np.array([[0, 0.2, 0.5, 1.0], [0.2, 0, 0.4, 1.0]])
        u = np.array([0, 0.2, 0.4, 0.5, 1.0])
        eq, opt, g, se = advanced.paired_curve(y, u)
        for j, z in enumerate(u):
            D = (y[0] > z).astype(int) - (y[1] > z).astype(int)
            self.assertAlmostEqual(g[j], D.mean())
            self.assertAlmostEqual(se[j], D.std(ddof=1) / 2)
        self.assertEqual(eq[-1], 0)
        self.assertEqual(opt[-1], 0)
        self.assertEqual(eq[0], 0.75)

    def test_p09_bounds(self):
        x, high, low = advanced.trials()
        self.assertEqual(x[40], 1000)
        np.testing.assert_allclose(
            [y[40] for y in high[:3]], [0.214715, 0.192405, 0.02231], atol=1e-12
        )
        for phase, curves in enumerate([high, low]):
            for row, prob in zip([[0.25, 0.25], [0.5, 0]], curves[:2], strict=True):
                rates = np.array([1.6, 0.4]) * np.exp(-np.array(row))
                d = 1.25 - np.array(row)
                if phase:
                    rates = rates[::-1]
                    d = d[::-1]
                A = rates.sum() / 2
                one = np.exp(-A) * sum(
                    rates * np.exp(-np.array([0, d[0] / 2])) * (-np.expm1(-d / 2)) / d
                )
                self.assertGreaterEqual(prob[0], one - 0.006)
                self.assertLessEqual(prob[0], one + 1 - np.exp(-A) * (1 + A) + 0.006)
                self.assertTrue(np.all(np.diff(prob) <= 0))

    def test_p10_roots(self):
        for x in np.linspace(0, 250, 51):
            p, q = advanced.allocation(x)

            def G(r):
                return (
                    0.6 * np.exp(-p) / (1 - 0.75 * r)
                    + 0.4 * np.exp(-q) / (1 - 2 * r)
                    - 1
                )

            L, R = advanced.annual(x)
            self.assertTrue(0 < R < 0.5 and L < 1)
            self.assertAlmostEqual(R, brentq(G, 0, 0.49999), places=11)
        opt = minimize_scalar(
            lambda z: -advanced.annual(z)[1], method="bounded", bounds=(0, 250)
        )
        self.assertAlmostEqual(opt.x, advanced.root_policy(), delta=0.0001)
        self.assertLess(advanced.root_policy(), 125 + 250 * np.log(1.5))

    def test_p11_recurrence(self):
        from itertools import product

        x, V, take = advanced.backward(100)
        candidates = [
            np.dot(advanced.WEIGHTS, np.exp(-np.array(z) / 500))
            for z in product(x, repeat=4)
            if sum(z) <= 500
        ]
        self.assertAlmostEqual(V[0, -1], min(candidates))
        self.assertEqual(sum(advanced.schedule(take)), 500)
        errors = []
        z = 250 + 250 * np.log(0.6)
        bound = 400 + 600 * np.exp(-z / 500) + 1000 * np.exp(-(500 - z) / 500)
        for step in (100, 50, 25, 5, 1):
            _, V, take = advanced.backward(step)
            errors.append(V[0, -1] - bound)
        self.assertTrue(min(errors) > 0 and max(np.diff(errors)) <= 1e-10)
        np.testing.assert_array_equal(advanced.schedule(take), [122, 0, 378, 0])
        np.testing.assert_array_equal(
            advanced.schedule(advanced.backward(weights=[800, 200] * 2)[2]),
            [250, 0, 250, 0],
        )

    def test_p12_quadrature(self):
        from scipy.integrate import quad

        for k in (0.5, 1.0):
            for x in (0, 125, advanced.tail_choice(k), 250):
                C, T, H = advanced.heavy(x, k)
                p, q = advanced.allocation(x)
                s = 25.25 - p
                integral = quad(
                    lambda t: 0.24 * math.exp(-k * p) / math.sqrt(100 + s * t), 0, 0.5
                )[0]
                integral += quad(
                    lambda t: (
                        0.16
                        * math.exp(-k * q)
                        / math.sqrt(100 + 0.5 * s + (25.25 - q) * t)
                    ),
                    0,
                    0.5,
                )[0]
                self.assertAlmostEqual(integral, H, places=13)
                self.assertAlmostEqual(T, 25 / (math.gamma(0.5) * C) ** 2)
                self.assertGreaterEqual(
                    C, advanced.heavy(advanced.tail_choice(k), k)[0]
                )

    def test_reject_invalid(self):
        for fn, args in [
            (advanced.paired_maxima, (2,)),
            (advanced.paired_maxima, (0, 1)),
            (advanced.annual, (251,)),
            (advanced.backward, (0,)),
            (advanced.backward, (3,)),
            (advanced.backward, (1, [0] * 4)),
            (advanced.heavy, (-1, 1)),
            (advanced.heavy, (25, 0.2)),
            (advanced.experiment, ("P11", "plan", 501)),
        ]:
            with self.assertRaises(ValueError):
                fn(*args)

    def test_p09_to_p12_controls(self):
        n = 0
        for code, (_, lo, hi, step, default) in advanced.SETTINGS.items():
            for mode, *_ in VIEWS[code]:
                for v in range(lo, hi + 1, step):
                    data = experiment(code, mode, v)
                    n += 1
                    self.assertTrue(np.all(np.diff(data["x"]) > 0))
                    self.assertTrue(v in data["x"])
                    self.assertTrue(np.all(np.isfinite(list(data["lines"].values()))))
                    if v in (lo, default, hi):
                        for compact in [True, False]:
                            ElementTree.fromstring(curve(data, compact=compact))
                        rows = list(csv.DictReader(io.StringIO(grid_csv(data))))
                        self.assertEqual(sum(int(r["selected"]) for r in rows), 1)
                        for name, y in data["lines"].items():
                            np.testing.assert_array_equal(
                                [float(r[name]) for r in rows], y
                            )
        self.assertEqual(n, 762)

    def test_sequence(self):
        import json
        from syllabus import LESSONS, DISCLAIMER

        root = Path(__file__).resolve().parents[1]
        self.assertEqual(list(LESSONS), [f"P{i:02d}" for i in range(1, 13)])
        self.assertEqual(set(VIEWS), set(LESSONS) - {"P02"})
        for i, (code, (title, _)) in enumerate(LESSONS.items(), 1):
            cells = json.loads((root / "notebooks" / (code + ".ipynb")).read_text())[
                "cells"
            ]
            prose = "\n".join(
                "".join(c["source"]) for c in cells if c["cell_type"] == "markdown"
            )
            self.assertTrue(prose.startswith(f"# {code} · {title}"))
            self.assertIn(DISCLAIMER, prose)
            for section in [
                "## Exercises",
                "## Worked solutions",
                "Doctoral extension" if code=="P02" else "## Assessed case · Solution",
            ]:
                self.assertIn(section, prose)
            if i < 12:
                self.assertIn(f"Next · P{i + 1:02d}", prose)
            if code != "P02":
                self.assertEqual(len(VIEWS[code]), 3)
                for mode, name, task, prompt, opts, answer, hint, why in VIEWS[code]:
                    self.assertEqual(len(set(opts)), 4)
                    self.assertTrue(opts[answer] and hint and why)


if __name__ == "__main__":
    unittest.main(verbosity=2)
