"""EE303 Project 6 - why the measured map differs from the ideal one: contact-resistance model.

Paper:       div(grad phi) = 0 on the square ring between the electrodes (same equation as the ideal model)
Ideal edge:  phi = phi_metal
Real edge:   phi = phi_metal + Lc * dphi/dn     (n: from the metal into the paper, phi_metal = 1 or 0)
             Lc = rc / Rs, "contact length" [cm]: the contact costs as much voltage as Lc cm of extra paper.
             rc [ohm*cm] is the contact resistance of 1 cm of electrode edge, Rs the sheet resistance [ohm/sq].

Eight unknowns: Lc on the 4 sides of the inner square and at the 4 corners of the frame (log-linear in between).
Algorithm: 1 read the raw volts, 2 divide by the inner-square voltage, 3 guess Lc, 4 solve the paper (finite
volumes, sparse LU), 5 compare at the 36 points, 6 change Lc (nonlinear least squares), repeat 4-6,
7 test: leave one point out, fit the other 35, predict it; do this for all 36.

Usage: python contact_model.py [trial1.csv trial2.csv] [--out DIR]
"""
import argparse
import csv
import json
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

A, B = 2.0, 9.0                                  # centre -> inner square edge, centre -> frame inner edge [cm]
SIDES = ("right", "top", "left", "bottom")
CORNERS = ("top-right", "top-left", "bottom-left", "bottom-right")
NAMES = [f"inner {s}" for s in SIDES] + [f"frame {c}" for c in CORNERS]
LOG_BOUNDS = (-4.0, 8.0)                         # ln(Lc/cm)


class Sheet:
    """Cell-centred finite-volume model of the paper; cell faces lie exactly on the electrode edges."""

    def __init__(self, h, points):
        self.h = h
        n = int(round(2 * B / h))
        c = -B + h * (np.arange(n) + 0.5)
        X, Y = np.meshgrid(c, c, indexing="ij")
        metal = (abs(X) < A) & (abs(Y) < A)
        idx = -np.ones((n, n), int)
        idx[~metal] = np.arange((~metal).sum())
        self.c, self.metal, self.N = c, metal, int((~metal).sum())
        self.diag0, rows, cols = np.zeros(self.N), [], []
        self.frame, self.inner = [], []
        for dx, dy, f in ((1, 0, 0), (0, 1, 1), (-1, 0, 2), (0, -1, 3)):
            i, j = np.where(~metal)
            k, ii, jj = idx[i, j], i + dx, j + dy
            out = (ii < 0) | (ii >= n) | (jj < 0) | (jj >= n)
            self.frame.append((f, k[out], X[i[out], j[out]], Y[i[out], j[out]]))
            i, j, k, ii, jj = i[~out], j[~out], k[~out], ii[~out], jj[~out]
            t = idx[ii, jj]
            m = t < 0
            self.inner.append(((f + 2) % 4, k[m]))          # face of the inner square seen from this cell
            np.add.at(self.diag0, k[~m], 1.0)
            rows += list(k[~m])
            cols += list(t[~m])
        self.rows, self.cols = np.array(rows), np.array(cols)
        r, c_, v = [], [], []                                # bilinear reading of phi at the probe points
        for a, (x, y) in enumerate(points):
            fx, fy = (x + B) / h - 0.5, (y + B) / h - 0.5
            i0, j0 = int(np.floor(fx + 1e-9)), int(np.floor(fy + 1e-9))
            for di, wx in ((0, 1 - fx + i0), (1, fx - i0)):
                for dj, wy in ((0, 1 - fy + j0), (1, fy - j0)):
                    if wx * wy > 1e-9:
                        r.append(a), c_.append(idx[i0 + di, j0 + dj]), v.append(wx * wy)
        self.probe = coo_matrix((v, (r, c_)), shape=(len(points), self.N)).tocsr()

    def solve(self, lc_in, lc_corner):
        """phi at the probe points. lc_in: 4 sides, lc_corner: 4 corners (cm). Lc = 0 gives the ideal model."""
        h, d, b = self.h, self.diag0.copy(), np.zeros(self.N)
        lc_in, lc_corner = np.asarray(lc_in, float), np.asarray(lc_corner, float)
        self._g = []
        for f, k, x, y in self.frame:
            p, q, t = {0: (3, 0, y), 1: (1, 0, x), 2: (2, 1, y), 3: (2, 3, x)}[f]
            w = (t + B) / (2 * B)
            L = np.zeros_like(t) if lc_corner.max() <= 0 else np.exp((1 - w) * np.log(lc_corner[p]) + w * np.log(lc_corner[q]))
            g = h / (h / 2 + L)
            np.add.at(d, k, g)
            self._g.append(("frame", f, k, g, L))
        for f, k in self.inner:
            g = np.full(len(k), h / (h / 2 + lc_in[f]))
            np.add.at(d, k, g)
            np.add.at(b, k, g)
            self._g.append(("inner", f, k, g, np.full(len(k), lc_in[f])))
        M = coo_matrix((np.r_[-np.ones(len(self.rows)), d],
                        (np.r_[self.rows, np.arange(self.N)], np.r_[self.cols, np.arange(self.N)]))).tocsc()
        self.u = splu(M).solve(b)
        return self.probe @ self.u

    def budget(self):
        """Current balance, R/Rs and the current-weighted voltage shares: inner contact, paper, frame contact."""
        I = {"inner": 0.0, "frame": 0.0}
        W = {"inner": 0.0, "frame": 0.0}
        for s, f, k, g, L in self._g:
            metal = 1.0 if s == "inner" else 0.0
            i = g * abs(metal - self.u[k])
            I[s] += i.sum()
            W[s] += (i * i / self.h * L).sum()              # power lost in the contact layer
        cur = I["inner"]
        return {"current_in": I["inner"], "current_out": I["frame"], "R_over_Rs": 1 / cur,
                "share_inner_contact": W["inner"] / cur, "share_frame_contact": W["frame"] / cur,
                "share_paper": 1 - (W["inner"] + W["frame"]) / cur}

    def field(self):
        F = np.full(self.metal.shape, np.nan)
        F[~self.metal] = self.u
        F[self.metal] = 1.0
        return F


def fit(sheet, phi, mask=None, start=None):
    mask = np.ones(len(phi), bool) if mask is None else mask
    fun = lambda p: np.r_[(sheet.solve(np.exp(p[:4]), np.exp(p[4:])) - phi)[mask], 2e-4 * (p - 2.5)]   # tiny pull keeps p finite
    return least_squares(fun, np.full(8, 2.5) if start is None else start, bounds=LOG_BOUNDS, diff_step=1e-3)


def leave_one_out(sheet, phi, start):
    out = np.zeros(len(phi))
    for i in range(len(phi)):
        m = np.ones(len(phi), bool)
        m[i] = False
        s = fit(sheet, phi, m, start)
        out[i] = phi[i] - sheet.solve(np.exp(s.x[:4]), np.exp(s.x[4:]))[i]
    return out


def read(path):
    with open(path, encoding="utf-8") as f:
        r = list(csv.DictReader(f))
    return ([x["point_id"] for x in r], np.array([[float(x["x_cm"]), float(x["y_cm"])] for x in r]),
            np.array([float(x["V_volt"]) for x in r]), float(r[0]["V_inner_volt"]))


def analyse(path, h_fit=0.25, h_fine=0.125, loo=True):
    ids, xy, V, Va = read(path)
    phi = V / Va
    coarse, fine = Sheet(h_fit, xy), Sheet(h_fine, xy)
    ideal = fine.solve(np.zeros(4), np.zeros(4))
    ideal_budget = fine.budget()
    s = fit(coarse, phi)
    s = fit(fine, phi, start=s.x)
    model = fine.solve(np.exp(s.x[:4]), np.exp(s.x[4:]))
    b = fine.budget()
    J = s.jac[:len(phi)]
    dof = len(phi) - 8
    sd = np.sqrt(((phi - model) ** 2).sum() / dof)
    se = sd * np.sqrt(np.diag(np.linalg.pinv(J.T @ J)))
    res = {"file": os.path.basename(path), "Va": Va, "n": len(phi), "Lc_cm": dict(zip(NAMES, np.exp(s.x).round(1).tolist())),
           "Lc_factor_1sigma": dict(zip(NAMES, np.exp(se).round(2).tolist())),
           "rmse_ideal_V": Va * np.sqrt(((phi - ideal) ** 2).mean()), "max_ideal_V": Va * abs(phi - ideal).max(),
           "rmse_model_V": Va * np.sqrt(((phi - model) ** 2).mean()), "max_model_V": Va * abs(phi - model).max(),
           "ideal_R_over_Rs": ideal_budget["R_over_Rs"], **{k: float(v) for k, v in b.items()}}
    if loo:
        e = leave_one_out(coarse, phi, s.x)
        res["rmse_loo_V"], res["max_loo_V"] = Va * np.sqrt((e ** 2).mean()), Va * abs(e).max()
    else:
        e = np.full(len(phi), np.nan)
    rows = [dict(point_id=i, x_cm=p[0], y_cm=p[1], V_measured=round(v, 3), phi_measured=round(v / Va, 4), phi_ideal=round(a, 4),
                 phi_contact_model=round(m, 4), V_ideal=round(a * Va, 3), V_contact_model=round(m * Va, 3),
                 V_measured_minus_model=round(v - m * Va, 3), V_left_out_error=round(o * Va, 3))
            for i, p, v, a, m, o in zip(ids, xy, V, ideal, model, e)]
    return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in res.items()}, rows, fine, s


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    raw = os.path.join(here, "..", "..", "experiment", "raw_data")
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", default=[os.path.join(raw, f"2026-12-29_trial{n}.csv") for n in (1, 2)])
    ap.add_argument("--out", default=os.path.join(here, "..", "results", "square", "contact"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    allr = {}
    for path in a.files:
        res, rows, _, _ = analyse(path)
        name = os.path.splitext(os.path.basename(path))[0]
        allr[name] = res
        with open(os.path.join(a.out, name + "_points.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(json.dumps(res, indent=1))
    with open(os.path.join(a.out, "contact_fit.json"), "w") as f:
        json.dump(allr, f, indent=1)


if __name__ == "__main__":
    main()
