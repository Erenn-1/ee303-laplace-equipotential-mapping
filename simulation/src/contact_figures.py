"""Figures and tables of the measured results (reads experiment/raw_data and results/square/contact, run contact_model.py first).
Usage: python contact_figures.py [setup_photo.jpg]"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import contact_model as cm          # noqa: E402
import laplace_square as ls         # noqa: E402

RES = os.path.join(HERE, "..", "results", "square", "contact")
FIG = os.path.join(HERE, "..", "figures", "square", "contact")
BLUE, RED, INK, GREY = "#1C4FA0", "#C2410C", "#1f1f1f", "#6B6B6B"
CU, PAPER, GLUE = "#D08A50", "#2B2B2B", "#F1DFA6"
ARMS = (("bottom", 18, "v", INK), ("right", 0, "o", RED), ("left", 12, "s", GREY), ("top", 6, "^", "#7C3AED"))
D = np.array([2.5, 3.5, 4.5, 5.5, 6.5, 7.5])


def load(n):
    with open(os.path.join(RES, f"2026-12-29_trial{n}_points.csv")) as f:
        r = list(csv.DictReader(f))
    return {k: np.array([float(x[k]) for x in r]) for k in r[0] if k != "point_id"}


def fitted_sheet(n, h=0.125):
    J = json.load(open(os.path.join(RES, "contact_fit.json")))[f"2026-12-29_trial{n}"]
    L = np.array([J["Lc_cm"][k] for k in cm.NAMES])
    s = cm.Sheet(h, np.array([[2.5, 0.5]]))
    s.solve(L[:4], L[4:])
    return s, J


def results_figure(size=(7.0, 2.75)):
    t2 = load(2)
    Va = 5.075
    fig, (a, b, c) = plt.subplots(1, 3, figsize=size, layout="constrained", gridspec_kw=dict(width_ratios=[1.12, 1, 1.12]))
    x = np.linspace(2.0, 9.0, 120)
    a.plot(x, Va * np.array([float(ls.exact_phi(v / 100, .005, .02, .09)) for v in x]), color=BLUE, lw=2)
    s, _ = fitted_sheet(2)
    F = s.field() * Va
    from scipy.interpolate import RegularGridInterpolator as RGI
    rd = RGI((s.c, s.c), F)
    xs = np.linspace(2.2, 8.9, 60)
    way = {"right": lambda r: (r, .5 + 0 * r), "top": lambda r: (-.5 + 0 * r, r), "left": lambda r: (-r, -.5 + 0 * r), "bottom": lambda r: (.5 + 0 * r, -r)}
    for name, i, mk, col in ARMS:
        a.plot(xs, rd(np.c_[way[name](xs)]), color=col, lw=1)
        a.plot(D, t2["V_measured"][i:i + 6], ls="none", marker=mk, ms=4, color=col, label=name)
    a.plot([2, 9], [Va, 0], "D", color="k", ms=4.5, clip_on=False)
    a.text(4.35, 3.0, "ideal contact", color=BLUE)
    a.set(xlim=(1.8, 9.2), ylim=(-.15, 5.4), xlabel="Distance from the centre (cm)", ylabel="V (V)", xticks=range(2, 10))
    a.legend(loc="upper right", ncols=1, handletextpad=.2, borderaxespad=0)
    b.plot([0, 5], [0, 5], color=GREY, lw=.8)
    b.plot(t2["V_ideal"], t2["V_measured"], "x", color=BLUE, ms=4, label="ideal contact")
    b.plot(t2["V_contact_model"], t2["V_measured"], "o", color=RED, ms=3.2, label="contact model")
    b.set(xlim=(0, 5), ylim=(0, 5), xlabel="Calculated V (V)", ylabel="Measured V (V)", xticks=range(6), yticks=range(6), aspect="equal")
    b.legend(loc="upper left", handletextpad=.2, borderaxespad=.2)
    lv = np.arange(.8, 2.41, .2)
    G = np.where(s.metal, np.nan, F)
    im = c.contourf(s.c, s.c, G.T, levels=lv, cmap="YlOrBr", extend="both")
    q = c.contour(s.c, s.c, G.T, levels=lv, colors=INK, linewidths=.5)
    c.add_patch(Rectangle((-2, -2), 4, 4, color=CU))
    c.scatter(t2["x_cm"], t2["y_cm"], c=t2["V_measured"], cmap=im.cmap, norm=im.norm, s=17, edgecolor="k", linewidth=.7, zorder=5)
    c.set(xlim=(-9, 9), ylim=(-9, 9), aspect="equal", xlabel="x (cm)", ylabel="y (cm)", xticks=(-9, -5, 0, 5, 9), yticks=(-9, -5, 0, 5, 9))
    fig.colorbar(im, ax=c, shrink=.85, label="V (V)", ticks=(.8, 1.2, 1.6, 2.0, 2.4))
    for ax, l in zip((a, b, c), "abc"):
        ax.set_title(f"({l})", loc="left", fontweight="bold")
    return fig


def setup_figure(photo, size=(7.0, 2.75)):
    fig = plt.figure(figsize=size, layout="constrained")
    g = fig.add_gridspec(1, 2, width_ratios=[1, 1.62])
    a, b = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    a.imshow(photo)
    a.set_axis_off()
    b.set(xlim=(0, 31), ylim=(-.6, 15))
    b.set_axis_off()
    b.add_patch(Rectangle((1, 3), 29, 1.2, color=PAPER))
    for x0, w in ((1, 5), (25, 5)):
        b.add_patch(Rectangle((x0, 4.2), w, .55, color=GLUE))
        b.add_patch(Rectangle((x0, 4.75), w, .8, color=CU))
    b.text(15.5, 2.0, "conductive paper: Laplace's equation, sheet resistance $R_s$", ha="center", va="center")
    b.annotate("copper, 5.075 V", (3.5, 5.3), (3.5, 8.0), ha="center", arrowprops=dict(arrowstyle="-", lw=.7))
    b.annotate("copper, 0 V", (27.5, 5.3), (27.5, 8.0), ha="center", arrowprops=dict(arrowstyle="-", lw=.7))
    b.annotate("adhesive = contact resistance $r_c$", (6, 4.5), (15.5, 6.4), ha="center", arrowprops=dict(arrowstyle="-", lw=.7))
    b.annotate("", (25, 4.5), (20.6, 6.2), arrowprops=dict(arrowstyle="-", lw=.7))
    x = [1, 6, 6, 25, 25, 30]
    b.plot([1, 6, 25, 30], [14.2, 14.2, 9.6, 9.6], color=BLUE, lw=1.6)
    b.plot([1, 6, 6, 25, 25, 30], [14.2, 14.2, 11.45, 10.53, 9.6, 9.6], color=RED, lw=1.6)
    b.text(13.5, 13.0, "ideal contact", color=BLUE, ha="left")
    b.text(6.5, 9.35, "real contact: V jumps at both edges", color=RED, ha="left")
    b.text(.2, 14.6, "V", ha="left", va="bottom")
    b.text(15.5, .3, "$\\varphi = \\varphi_{metal} + L_c\\,\\partial\\varphi/\\partial n$ at the edges,   $L_c = r_c/R_s$", ha="center")
    for ax, l in ((a, "a"), (b, "b")):
        ax.set_title(f"({l})", loc="left", fontweight="bold")
    return fig


def tables():
    """Mean of the four symmetric points: exact, simulation, measured, contact model."""
    out = []
    ex = lambda x, y: float(ls.exact_phi(x / 100, y / 100, .02, .09))
    t1, t2 = load(1), load(2)
    fd = ls.solve_laplace_square(.02, .09, .0005, 1.0, method="direct")
    for name, x, y, ids in [("side", d, .5, [i + 6 * k for k in range(4)]) for i, d in enumerate(D)] + \
                           [("corner", d, d, [24 + i + 3 * k for k in range(4)]) for i, d in enumerate((3.5, 5.5, 7.5))]:
        m = t2["phi_measured"][ids]
        out.append(dict(direction=name, distance_cm=x, phi_exact=round(ex(x, y), 4), phi_fd=round(float(np.ravel(ls.interpolate(fd, x / 100, y / 100))[0]), 4),
                        phi_trial1=round(t1["phi_measured"][ids].mean(), 3), phi_trial2=round(m.mean(), 3),
                        spread_trial2=round(m.max() - m.min(), 3), phi_contact_model=round(t2["phi_contact_model"][ids].mean(), 3)))
    with open(os.path.join(RES, "mean_of_four.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, out[0].keys())
        w.writeheader()
        w.writerows(out)
    return out


def tolerance():
    """How good must a contact be? Same Lc everywhere, compared with the ideal map."""
    xy = np.c_[load(2)["x_cm"], load(2)["y_cm"]]
    s = cm.Sheet(0.1, np.r_[xy, [[2.1, 0], [8.9, 0]]])
    ref = s.solve(np.zeros(4), np.zeros(4))
    rows = []
    for L in (0, .02, .05, .1, .2, .5, 1, 2, 5, 10, 20):
        p = ref if L == 0 else s.solve(np.full(4, L), np.full(4, L))
        rows.append(dict(Lc_cm=L, max_dphi_36=round(abs(p - ref)[:36].max(), 4), phi_1mm_outside_square=round(p[36], 3),
                         phi_1mm_inside_frame=round(p[37], 3), R_over_Rs=round(s.budget()["R_over_Rs"], 4) if L else 0.2255))
    with open(os.path.join(RES, "contact_tolerance.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    os.makedirs(FIG, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7.5, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400})
    for r in tables() + tolerance():
        print(r)
    results_figure().savefig(os.path.join(FIG, "results_trial2.png"))
    if len(sys.argv) > 1:
        setup_figure(plt.imread(sys.argv[1])).savefig(os.path.join(FIG, "setup_and_contact.png"))


if __name__ == "__main__":
    main()
