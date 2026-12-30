"""Process raw CSV files measured on the square electrodes -> table, summary, figure.

Usage (project root):
  python -I simulation/src/process_measurements_square.py [--raw FILE_OR_DIR ...] [--out-dir DIR]
         [--inner M | R T L B] [--outer M | R T L B] [--u-pos M] [--no-figures]
--inner/--outer: measured distances [m] from the printed centre to the electrode edges, either one
value or four in the order right top left bottom. Raw files are only READ. Rows whose notes contain
'SENTETIK' switch on the prefix 'SENTETIK_' (code tests only, never real data).

phi = V_measured / V_inner_electrode. Reference: exact solution if all sides are equal, otherwise
finite differences for the measured geometry.
  u_c^2 = (|grad phi| u_pos)^2 + (u_res/V_in)^2 + (phi u_res/V_in)^2 + (s/sqrt(n))^2,  u_res = res/sqrt(12)
Success criterion (fixed before any measurement): >= 90 % of the points with |phi - phi_ref| <= 2 u_c.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import laplace_square as ls    # noqa: E402
import square_plan as sp       # noqa: E402

REQUIRED = ["point_id", "repeat", "x_m", "y_m", "V_measured_V", "V_inner_electrode_V", "meter_resolution_V"]
COVERAGE_K, COVERAGE_TARGET, PERCENT_FLOOR = 2.0, 0.90, 0.1
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RAW = os.path.join(HERE, "..", "..", "experiment", "raw_data")
DEFAULT_OUT = os.path.join(HERE, "..", "..", "experiment", "processed_data")


def _f(x):
    x = (x or "").strip().replace(",", ".")
    return float(x) if x else None


def read_rows(paths):
    """Return (rows, n_skipped, synthetic). Incomplete rows are skipped."""
    rows, skipped, synthetic = [], 0, False
    for p in paths:
        with open(p, newline="", encoding="utf-8-sig") as fh:
            head = fh.readline()
            fh.seek(0)
            rd = csv.DictReader(fh, delimiter=";" if head.count(";") > head.count(",") else ",")
            missing = [c for c in REQUIRED if c not in (rd.fieldnames or [])]
            if missing:
                raise ValueError(f"{p}: missing columns {missing}")
            for r in rd:
                synthetic |= "SENTETIK" in (r.get("notes") or "").upper()
                try:
                    v, vin, res, x, y, rep = (_f(r[c]) for c in ("V_measured_V", "V_inner_electrode_V",
                                              "meter_resolution_V", "x_m", "y_m", "repeat"))
                except ValueError:
                    skipped += 1
                    continue
                if None in (v, vin, res, x, y, rep) or vin <= 0 or res <= 0:
                    skipped += 1
                    continue
                rows.append({"point_id": r["point_id"].strip(), "x_m": x, "y_m": y, "Vin": vin, "res": res, "phi": v / vin})
    return rows, skipped, synthetic


def process(rows, inner=sp.A_M, outer=sp.B_M, u_pos=0.0005):
    """Per-point table and summary dict (no file I/O)."""
    i, o = ls.edges(inner), ls.edges(outer)
    ref, r_ratio, kind = ls.reference(inner, outer)
    plan, pts = sp.by_id(), []
    for pid in sorted({r["point_id"] for r in rows}):
        g = [r for r in rows if r["point_id"] == pid]
        x, y = g[0]["x_m"], g[0]["y_m"]
        if any(abs(r["x_m"] - x) > 1e-6 or abs(r["y_m"] - y) > 1e-6 for r in g):
            raise ValueError(f"{pid}: repeats carry different coordinates")
        if not (-o[2] < x < o[0] and -o[3] < y < o[1]) or (-i[2] <= x <= i[0] and -i[3] <= y <= i[1]):
            raise ValueError(f"{pid}: ({x}, {y}) m is not on the paper between the electrodes")
        phi = np.array([r["phi"] for r in g])
        pts.append({"point_id": pid, "group": plan.get(pid, {}).get("group", ""), "x_m": x, "y_m": y,
                    "n_repeats": len(g), "phi_measured": float(phi.mean()),
                    "phi_std": float(phi.std(ddof=1)) if len(g) > 1 else float("nan"),
                    "_vin": float(np.mean([r["Vin"] for r in g])), "_res": float(np.mean([r["res"] for r in g]))})
    X, Y = np.array([p["x_m"] for p in pts]), np.array([p["y_m"] for p in pts])
    e = 1e-5 if kind == "exact" else 1e-3
    pr = np.asarray(ref(X, Y)).ravel()
    grad = np.hypot(np.ravel(ref(X + e, Y)) - np.ravel(ref(X - e, Y)),
                    np.ravel(ref(X, Y + e)) - np.ravel(ref(X, Y - e))) / (2 * e)
    for p, f, gr in zip(pts, pr, grad):
        vin, u_res, n = p.pop("_vin"), p.pop("_res") / np.sqrt(12.0), p["n_repeats"]
        t = {"u_pos": gr * u_pos, "u_V": u_res / vin, "u_Vin": p["phi_measured"] * u_res / vin,
             "u_A": p["phi_std"] / np.sqrt(n) if n > 1 else 0.0}
        u_c = float(np.sqrt(sum(v * v for v in t.values())))
        d = p["phi_measured"] - float(f)
        p.update({"phi_reference": float(f), **{k: float(v) for k, v in t.items()}, "u_c": u_c, "d_phi": d,
                  "pct_err": 100 * d / float(f) if f > PERCENT_FLOOR else None, "within_2uc": bool(abs(d) <= COVERAGE_K * u_c)})
    d = np.array([p["d_phi"] for p in pts])
    cov = float(np.mean([p["within_2uc"] for p in pts]))
    sym = {}
    for name in sorted({p["group"] for p in pts if p["group"]}):
        g = [p for p in pts if p["group"] == name]
        if len(g) > 1:
            # deviations from the reference, so unequal electrode distances do not count as asymmetry
            s, lim = float(np.ptp([p["d_phi"] for p in g])), float(COVERAGE_K * np.sqrt(2) * max(p["u_c"] for p in g))
            sym[name] = {"n": len(g), "spread_phi": s, "limit": lim, "ok": bool(s <= lim)}
    return pts, {"n_points": len(pts), "n_rows": len(rows), "inner_edges_m": i.tolist(), "outer_edges_m": o.tolist(),
                 "reference": kind, "R_over_Rs_expected": float(r_ratio), "u_pos_m": u_pos,
                 "rmse_phi": float(np.sqrt(np.mean(d ** 2))), "mean_dphi": float(d.mean()), "max_abs_dphi": float(np.abs(d).max()),
                 "coverage_within_2uc": cov, "coverage_target": COVERAGE_TARGET, "criterion_met": bool(cov >= COVERAGE_TARGET),
                 "fourfold_symmetry": sym}


def write_outputs(pts, summary, out_dir, prefix="", figures=True):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, prefix + "square_processed_points.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pts[0].keys()))
        w.writeheader()
        w.writerows(pts)
    with open(os.path.join(out_dir, prefix + "square_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if not figures:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a, b = float(np.mean(summary["inner_edges_m"])), float(np.mean(summary["outer_edges_m"]))
    d = np.linspace(a, b, 120)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    axs[0].plot(d * 100, ls.exact_phi(d, 0 * d + min(sp.OFFSET_M, a), a, b), color="tab:blue", label="theory, arms (5 mm beside the axis)")
    axs[0].plot(d * 100, ls.exact_phi(d, d, a, b), color="tab:orange", label="theory, diagonals")
    for diag, c in ((False, "tab:blue"), (True, "tab:orange")):
        g = [p for p in pts if (abs(abs(p["x_m"]) - abs(p["y_m"])) < 1e-6) == diag]
        if g:
            axs[0].errorbar([max(abs(p["x_m"]), abs(p["y_m"])) * 100 for p in g], [p["phi_measured"] for p in g],
                            yerr=[2 * p["u_c"] for p in g], fmt="o", ms=3, color=c, elinewidth=.8, capsize=2)
    axs[0].set_xlabel("larger of |x|, |y| (cm)"); axs[0].set_ylabel("$\\phi = V/V_{inner}$"); axs[0].legend(fontsize=8); axs[0].grid(alpha=.3)
    sc = axs[1].scatter([p["x_m"] * 100 for p in pts], [p["y_m"] * 100 for p in pts], c=[p["d_phi"] for p in pts],
                        cmap="coolwarm", vmin=-.05, vmax=.05, edgecolors="k", s=48)
    for q in (a, b):
        axs[1].plot(np.array([-1, 1, 1, -1, -1]) * q * 100, np.array([-1, -1, 1, 1, -1]) * q * 100, "k", lw=1.2)
    axs[1].set_aspect("equal"); axs[1].set_xlabel("x (cm)"); axs[1].set_ylabel("y (cm)")
    fig.colorbar(sc, ax=axs[1], label="measured $-$ theory, $\\Delta\\phi$")
    fig.suptitle(("SYNTHETIC TEST DATA - " if prefix else "") + "Square electrodes, bars: $\\pm 2u_c$", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, prefix + "square_comparison.png"), dpi=200); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", default=[DEFAULT_RAW])
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--inner", nargs="+", type=float, default=[sp.A_M])
    ap.add_argument("--outer", nargs="+", type=float, default=[sp.B_M])
    ap.add_argument("--u-pos", type=float, default=0.0005)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    paths = []
    for r in a.raw:
        paths += sorted(glob.glob(os.path.join(r, "*.csv"))) if os.path.isdir(r) else [r]
    if not paths:
        sys.exit("No raw CSV files found (experiment/raw_data is empty: no measurement has been made).")
    if any(os.path.abspath(os.path.dirname(p)) == os.path.abspath(a.out_dir) for p in paths):
        sys.exit("--out-dir must differ from the directory of the raw files.")
    rows, skipped, synthetic = read_rows(paths)
    if not rows:
        sys.exit(f"No complete rows in {paths}.")
    pts, summary = process(rows, a.inner, a.outer, a.u_pos)
    summary.update({"skipped_incomplete_rows": skipped, "synthetic": synthetic, "raw_files": [os.path.basename(p) for p in paths]})
    write_outputs(pts, summary, a.out_dir, "SENTETIK_" if synthetic else "", not a.no_figures)
    print(json.dumps({k: summary[k] for k in ("n_points", "reference", "R_over_Rs_expected", "rmse_phi", "max_abs_dphi",
                                              "coverage_within_2uc", "criterion_met", "synthetic")}, indent=2))


if __name__ == "__main__":
    main()
