"""Tests for the square-electrode code. Acceptance limits were set from theory, not from the results.
Run: python -I -m unittest discover -s simulation/tests -p "test_square.py" -v
"""
import csv
import hashlib
import os
import sys
import tempfile
import unittest

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
sys.path.insert(0, SRC)
import laplace_square as ls                    # noqa: E402
import make_square_templates as mt             # noqa: E402
import process_measurements_square as pm       # noqa: E402
import square_plan as sp                       # noqa: E402

A, B = sp.A_M, sp.B_M
P = sp.measurement_points()
X, Y = np.array([p["x_m"] for p in P]), np.array([p["y_m"] for p in P])


def digest(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


class Exact(unittest.TestCase):
    def test_boundaries_and_symmetry(self):
        self.assertTrue(np.all(ls.exact_phi([0, A, -A, .01], [0, .01, A, A], A, B) == 1))
        self.assertTrue(np.all(ls.exact_phi([B, 0, .05], [.03, -B, B], A, B) == 0))
        f = ls.exact_phi(X, Y, A, B)
        np.testing.assert_allclose(ls.exact_phi(-Y, X, A, B), f, atol=1e-12)
        np.testing.assert_allclose(ls.exact_phi(Y, X, A, B), f, atol=1e-12)

    def test_is_harmonic(self):
        h = 2e-4
        lap = (ls.exact_phi(X + h, Y, A, B) + ls.exact_phi(X - h, Y, A, B) + ls.exact_phi(X, Y + h, A, B)
               + ls.exact_phi(X, Y - h, A, B) - 4 * ls.exact_phi(X, Y, A, B)) / h ** 2
        self.assertLess(np.abs(lap).max(), 1.0)        # terms are ~ 1/h^2 = 2.5e7

    def test_resistance_against_circular_bounds(self):
        # inscribed/circumscribed circles bracket the square coax: more metal -> less resistance
        lo = np.log(B / (A * 2 ** .5)) / (2 * np.pi)
        hi = np.log(B * 2 ** .5 / A) / (2 * np.pi)
        self.assertTrue(lo < ls.exact_resistance_ratio(A, B) < hi)

    def test_published_square_coax(self):
        # b/a = 4, vacuum: C = 42.893400549082 pF/m (arXiv:2607.26242, Appendix C); R/R_s = eps0/C
        self.assertAlmostEqual(8.8541878128 / ls.exact_resistance_ratio(.25, 1.0), 42.893400549082, delta=1e-6)

    def test_narrow_gap_limit(self):
        # nearly touching squares: 4 strips of width a+b plus 4 corners of 0.559 squares each (Cockcroft)
        a, b = .06, .07
        g = 8 * a / (b - a) + 4 * 0.5588
        self.assertAlmostEqual(1 / ls.exact_resistance_ratio(a, b) / g, 1, delta=2e-3)


class FiniteDifference(unittest.TestCase):
    def test_boundary_maximum_flux(self):
        s = ls.solve_laplace_square(A, B, .001, 5.0)
        self.assertTrue(s["converged"])
        self.assertTrue(np.all(s["V"][s["metal"]] == 5) and np.all(s["V"][0] == 0) and np.all(s["V"][:, -1] == 0))
        self.assertTrue(s["V"].min() >= 0 and s["V"].max() <= 5)
        qi, qo = ls.flux(s)
        self.assertAlmostEqual(qi / qo, 1, delta=1e-7)

    def test_sor_equals_direct(self):
        a = ls.solve_laplace_square(A, B, .002, 1.0)["V"]
        b = ls.solve_laplace_square(A, B, .002, 1.0, method="direct")["V"]
        self.assertLess(np.abs(a - b).max(), 1e-8)

    def test_order_four_thirds(self):
        ex, e = ls.exact_phi(X, Y, A, B), []
        for h in (.002, .001, .0005):
            e.append(np.abs(ls.interpolate(ls.solve_laplace_square(A, B, h, 1., method="direct"), X, Y) - ex).max())
        p = np.log2(np.array(e[:-1]) / np.array(e[1:]))
        self.assertTrue(np.all((p > 1.2) & (p < 1.5)), p)
        self.assertLess(e[-1], 1e-3)

    def test_unequal_edges(self):
        ref, r, kind = ls.reference((A,) * 4, (B, B + 1e-7, B, B))
        self.assertNotEqual(kind, "exact")
        self.assertLess(np.abs(np.ravel(ref(X, Y)) - ls.exact_phi(X, Y, A, B)).max(), 2e-4)
        self.assertAlmostEqual(r, ls.exact_resistance_ratio(A, B), delta=2e-5)
        up = ls.reference((A,) * 4, (B, .10, B, B))[0]
        self.assertGreater(up([-.005], [.075])[0], ls.exact_phi(-.005, .075, A, B) + .02)   # frame further away -> higher phi


class PlanAndProcessing(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(len(P), 36)
        for p in P:                                    # every point is the middle of a printed 1 cm cell
            for c in (p["x_m"], p["y_m"]):
                self.assertAlmostEqual((abs(c) * 100) % 1, .5, places=9)
        self.assertEqual(len({(p["x_m"], p["y_m"]) for p in P}), 36)
        o = mt.order([p["point_id"] for p in P])
        self.assertEqual(len(set(o)), 108)

    def synth(self, path, phi, vin=4.09, noise=.004, sep=","):
        rng = np.random.default_rng(1)
        with open(path, "w", newline="") as f:
            w = csv.writer(f, delimiter=sep)
            w.writerow(mt.COLUMNS)
            for k in range(3):
                for p, q in zip(P, phi):
                    v = [p["x_m"], p["y_m"], round(vin * (q + noise * rng.standard_normal()), 3), "", vin]
                    if sep == ";":
                        v = [str(t).replace(".", ",") for t in v]
                    w.writerow([p["point_id"], k + 1, *v, "", "", "0.001", "", "", "", "", "SENTETIK"])

    def run_case(self, phi, sep=",", **k):
        with tempfile.TemporaryDirectory() as t:
            raw = os.path.join(t, "raw"); os.mkdir(raw); f = os.path.join(raw, "SENTETIK.csv")
            self.synth(f, phi, sep=sep)
            before = digest(f)
            rows, sk, syn = pm.read_rows([f])
            self.assertTrue(syn and sk == 0 and len(rows) == 108)
            pts, s = pm.process(rows, **k)
            pm.write_outputs(pts, s, os.path.join(t, "o"), "SENTETIK_", figures=False)
            self.assertEqual(before, digest(f))
            return pts, s

    def test_consistent_data_pass(self):
        for sep in ",;":
            pts, s = self.run_case(ls.exact_phi(X, Y, A, B), sep)
            self.assertTrue(s["criterion_met"])
            self.assertTrue(all(g["ok"] for g in s["fourfold_symmetry"].values()))

    def test_circular_formula_fails(self):          # negative control: ln(b/r)/ln(b/a) is not this geometry
        pts, s = self.run_case(np.log(B / np.hypot(X, Y)) / np.log(B / A))
        self.assertFalse(s["criterion_met"])

    def test_shifted_top_edge(self):
        phi = np.ravel(ls.reference((A,) * 4, (B, .10, B, B))[0](X, Y))
        self.assertTrue(self.run_case(phi, inner=A, outer=[B, .10, B, B])[1]["criterion_met"])
        s = self.run_case(phi)[1]
        self.assertFalse(all(g["ok"] for g in s["fourfold_symmetry"].values()))

    def test_empty_template_stops(self):
        with tempfile.TemporaryDirectory() as t:
            sys.argv = ["x", os.path.join(t, "e")]
            mt.main()
            with self.assertRaises(SystemExit):
                pm.main(["--raw", os.path.join(t, "e", "measurement_template_square.csv"), "--out-dir", os.path.join(t, "o")])


if __name__ == "__main__":
    unittest.main()
