"""Run the square-electrode Laplace simulation and write results/figures.

Usage (project root): python simulation/src/run_simulation_square.py [--out-dir D] [--fig-dir D] [--no-figures]
Outputs (default simulation/results/square and simulation/figures/square):
  default_run.json, grid_convergence.csv, profiles.csv, comparison_points.csv, fig_*.png
All data are SIMULATION / EXACT-SOLUTION values. No experimental data.
"""
import argparse
import csv
import json
import os
import platform
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import laplace_square as ls    # noqa: E402
import square_plan as sp       # noqa: E402

A, B = sp.A_M, sp.B_M
V_INNER, V_OUTER = 5.0, 0.0
H_DEFAULT = 0.0005
LEVELS = (0.004, 0.002, 0.001, 0.0005, 0.00025)
TOL = 1e-11


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def points_xy():
    pts = sp.measurement_points()
    return pts, np.array([p["x_m"] for p in pts]), np.array([p["y_m"] for p in pts])


def grid_study():
    pts, x, y = points_xy()
    ex = ls.exact_phi(x, y, A, B)
    rex = ls.exact_resistance_ratio(A, B)
    rows = []
    for h in LEVELS:
        s = ls.solve_laplace_square(A, B, h, 1.0, method="direct")
        d = ls.interpolate(s, x, y) - ex
        qi, qo = ls.flux(s)
        rows.append({"h_mm": h * 1000, "nodes": int(s["V"].size), "max_abs_dphi": float(np.abs(d).max()),
                     "rmse_dphi": float(np.sqrt(np.mean(d ** 2))), "R_over_Rs": ls.resistance_ratio(s),
                     "R_error_pct": 100 * (ls.resistance_ratio(s) / rex - 1), "flux_imbalance": abs(qi - qo) / qi,
                     "order_dphi": "", "order_R": ""})
    for r0, r1 in zip(rows, rows[1:]):
        r1["order_dphi"] = float(np.log2(r0["max_abs_dphi"] / r1["max_abs_dphi"]))
        r1["order_R"] = float(np.log2(r0["R_error_pct"] / r1["R_error_pct"]))
    return rows


def _square(ax, half, **k):
    ax.plot(np.array([-1, 1, 1, -1, -1]) * half * 100, np.array([-1, -1, 1, 1, -1]) * half * 100, **k)


def make_figures(sol, rows, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, y, V = sol["x"] * 100, sol["y"] * 100, sol["V"]
    pts, px, py = points_xy()
    cond = "inner side 4 cm, outer inner-side 18 cm, 5 V / 0 V"

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    m = ax.pcolormesh(x, y, V.T, shading="gouraud", cmap="viridis", vmin=0, vmax=V_INNER)
    for q in (A, B):
        _square(ax, q, color="k", lw=1.8)
    k = slice(None, None, 20)
    ex, ey = ls.electric_field(sol)
    n = np.hypot(ex, ey)
    n[n == 0] = np.nan
    ax.quiver(x[k], y[k], (ex / n)[k, k].T, (ey / n)[k, k].T, color="w", alpha=.75, scale=38, width=.003)
    ax.set_aspect("equal"); ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)")
    ax.set_title("Potential and direction of E\n" + cond, fontsize=10)
    fig.colorbar(m, ax=ax, label="V (volt)")
    fig.text(.01, .01, "simulation, not measured", fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig_potential_map.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    lev = np.linspace(.1, .9, 9)
    cs = ax.contour(x, y, V.T / V_INNER, levels=lev, colors="tab:blue", linewidths=1.3)
    ax.clabel(cs, fmt="%.1f", fontsize=7)
    g = np.linspace(-B, B, 91) * .999
    gx, gy = np.meshgrid(g, g, indexing="ij")
    ax.contour(g * 100, g * 100, ls.exact_phi(gx, gy, A, B).T, levels=lev, colors="tab:orange", linewidths=.9, linestyles="--")
    ax.plot([], [], color="tab:blue", label="finite differences"); ax.plot([], [], "--", color="tab:orange", label="exact (conformal map)")
    ax.plot(px * 100, py * 100, "k.", ms=4, label="36 probe points")
    for q in (A, B):
        _square(ax, q, color="k", lw=1.8)
    ax.set_aspect("equal"); ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)")
    ax.set_title("Equipotential lines, $\\phi$ = 0.1 ... 0.9", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig_equipotentials.png"), dpi=200); plt.close(fig)

    d = np.linspace(A, B, 141)
    mid, dia = ls.exact_phi(d, 0 * d, A, B), ls.exact_phi(d, d, A, B)
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2))
    axs[0].plot(d * 100, mid, color="tab:blue", label="towards a side (y = 0)")
    axs[0].plot(d * 100, dia, color="tab:orange", label="towards a corner (y = x)")
    q = slice(None, None, 10)
    axs[0].plot(d[q] * 100, ls.interpolate(sol, d[q], 0 * d[q]) / V_INNER, "o", ms=4, color="tab:blue", mfc="none")
    axs[0].plot(d[q] * 100, ls.interpolate(sol, d[q], d[q]) / V_INNER, "o", ms=4, color="tab:orange", mfc="none")
    axs[0].plot([], [], "ko", mfc="none", ms=4, label="finite differences")
    axs[0].set_ylabel("$\\phi$ = V / V$_{inner}$"); axs[0].legend(fontsize=8)
    axs[1].plot(d * 100, -np.gradient(mid, d, edge_order=2) * V_INNER, color="tab:blue")
    r2 = np.sqrt(2)
    axs[1].plot(d[2:] * 100, (-np.gradient(dia, d, edge_order=2) / r2 * V_INNER)[2:], color="tab:orange")
    axs[1].set_ylabel("|E| (V/m)"); axs[1].set_ylim(0, 260)
    for a in axs:
        a.set_xlabel("distance of the crossed side from the centre, x (cm)"); a.grid(alpha=.3)
    fig.suptitle("Lines: exact solution; circles: finite differences", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig_profiles.png"), dpi=200); plt.close(fig)

    h = np.array([r["h_mm"] for r in rows])
    fig, ax = plt.subplots(figsize=(6, 4.6))
    e = np.array([r["max_abs_dphi"] for r in rows])
    ax.loglog(h, e, "o-", label="max |$\\Delta\\phi$| at the 36 points")
    ax.loglog(h, [abs(r["R_error_pct"]) / 100 for r in rows], "s-", label="|$\\Delta R$|/R")
    ax.loglog(h, e[0] * (h / h[0]) ** (4 / 3), "k:", label="slope 4/3 (270° corner theory)")
    ax.set_xlabel("grid step h (mm)"); ax.set_ylabel("error against the exact solution")
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fig_grid_convergence.png"), dpi=200); plt.close(fig)


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(here, "..", "results", "square"))
    ap.add_argument("--fig-dir", default=os.path.join(here, "..", "figures", "square"))
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    sol = ls.solve_laplace_square(A, B, H_DEFAULT, V_INNER, V_OUTER, tol=TOL)
    rows = grid_study()
    pts, x, y = points_xy()
    ex, num = ls.exact_phi(x, y, A, B), ls.interpolate(sol, x, y) / V_INNER
    e = 1e-5
    grad = np.hypot(ls.exact_phi(x + e, y, A, B) - ls.exact_phi(x - e, y, A, B),
                    ls.exact_phi(x, y + e, A, B) - ls.exact_phi(x, y - e, A, B)) / (2 * e)
    write_csv(os.path.join(a.out_dir, "comparison_points.csv"),
              [{**p, "phi_exact": float(u), "phi_simulation": float(v), "abs_diff": float(v - u),
                "V_exact_V": float(u * V_INNER), "grad_phi_per_m": float(g)}
               for p, u, v, g in zip(pts, ex, num, grad)])
    d = np.linspace(A, B, 71)
    write_csv(os.path.join(a.out_dir, "profiles.csv"),
              [{"d_m": float(t), "phi_side": float(u), "phi_corner": float(v)} for t, u, v in
               zip(d, ls.exact_phi(d, 0 * d, A, B), ls.exact_phi(d, d, A, B))])
    write_csv(os.path.join(a.out_dir, "grid_convergence.csv"), rows)
    import scipy
    p = ls.exact_parameters(A, B)
    summary = {"data_type": "simulation_and_exact_solution_only_no_experimental_data",
               "geometry": {"inner_side_m": 2 * A, "outer_inner_side_m": 2 * B, "V_inner_V": V_INNER, "V_outer_V": V_OUTER},
               "solver": {"method": "second-order FD, Cartesian grid, red-black SOR", "h_m": H_DEFAULT, "tol": TOL,
                          "iterations": sol["iterations"], "residual": sol["residual"], "converged": sol["converged"]},
               "exact": {"elliptic_parameter_m": float(p["m"]), "R_over_Rs": ls.exact_resistance_ratio(A, B)},
               "at_36_points": {"max_abs_dphi": float(np.abs(num - ex).max()), "rmse_dphi": float(np.sqrt(np.mean((num - ex) ** 2)))},
               "R_over_Rs_numeric": ls.resistance_ratio(sol),
               "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}}
    with open(os.path.join(a.out_dir, "default_run.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if not a.no_figures:
        os.makedirs(a.fig_dir, exist_ok=True)
        make_figures(sol, rows, a.fig_dir)
    print(json.dumps({"converged": sol["converged"], **summary["at_36_points"], "R/Rs exact": summary["exact"]["R_over_Rs"],
                      "R/Rs numeric": summary["R_over_Rs_numeric"]}, indent=1))


if __name__ == "__main__":
    main()
