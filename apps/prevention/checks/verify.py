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


if __name__ == "__main__":
    unittest.main(verbosity=2)
