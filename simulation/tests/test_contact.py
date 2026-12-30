"""Checks of contact_model.py. Run: python -m unittest discover -s tests"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import contact_model as cm          # noqa: E402
import resistance_ohm as ro         # noqa: E402
import laplace_square as ls         # noqa: E402
import square_plan as sp            # noqa: E402

XY = np.array([[p["x_m"] * 100, p["y_m"] * 100] for p in sp.measurement_points()])


class Contact(unittest.TestCase):
    def test_zero_contact_is_the_exact_ideal_map(self):
        s = cm.Sheet(0.125, XY)
        ex = np.array([ls.exact_phi(x / 100, y / 100, .02, .09) for x, y in XY]).ravel()
        self.assertLess(abs(s.solve(np.zeros(4), np.zeros(4)) - ex).max(), 0.002)
        self.assertLess(abs(s.budget()["R_over_Rs"] / 0.2251246648 - 1), 0.005)

    def test_current_balance_and_shares(self):
        s = cm.Sheet(0.25, XY)
        s.solve([14, 36, 20, 7], [110, 13, 15, 15])
        b = s.budget()
        self.assertAlmostEqual(b["current_in"], b["current_out"], 10)
        # same map, contact voltage computed independently from the dissipated power in the paper
        F = s.u
        q = F[s.rows] - F[s.cols]
        paper = 0.5 * (q ** 2).sum() + sum((g * abs((1.0 if t == "inner" else 0.0) - F[k])) @ (g * abs((1.0 if t == "inner" else 0.0) - F[k])) / 2
                                           for t, f, k, g, L in s._g)
        self.assertAlmostEqual(paper / b["current_in"], b["share_paper"], 10)

    def test_resistance_in_ohms(self):
        w, Rs, rc = 3.0, 20.0, 50.0                          # known strip -> two readings -> same values back
        r = ro.from_strip(w, 8, (Rs * 8 + 2 * rc) / w, 4, (Rs * 4 + 2 * rc) / w)
        self.assertAlmostEqual(r["Rs_kohm_per_sq"], Rs, 9)
        self.assertAlmostEqual(r["rc_kohm_cm"], rc, 9)
        s = cm.Sheet(0.25, XY)
        s.solve([14, 36, 20, 7], [110, 13, 15, 15])
        m = ro.from_map({**s.budget(), "Lc_cm": {}}, 30.0)
        self.assertAlmostEqual(m["inner_contact_kohm"] + m["paper_kohm"] + m["frame_contact_kohm"], 30.0, 9)

    def test_known_contacts_are_recovered(self):
        s = cm.Sheet(0.5, XY)
        true = np.array([14, 36, 20, 7, 60, 13, 15, 10.])
        r = cm.fit(s, s.solve(true[:4], true[4:]))
        self.assertLess(abs(np.exp(r.x) / true - 1).max(), 0.05)


if __name__ == "__main__":
    unittest.main()
