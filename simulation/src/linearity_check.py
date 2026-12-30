"""Is the voltage drop along the sides linear?  Fits V = a + b*d and V = a + b*ln(d) to the six distances 2.5 ... 7.5 cm.
Usage: python src/linearity_check.py      (reads ../experiment/raw_data/*.csv, no file is changed)"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
D = np.arange(2.5, 8.0)


def fit(x, y):
    """Least-squares straight line of y against x: intercept, slope, R^2, RMSE."""
    slope = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
    a = y.mean() - slope * x.mean()
    r = y - a - slope * x
    return a, slope, 1 - (r @ r) / ((y - y.mean()) ** 2).sum(), np.sqrt((r @ r) / len(y))


def report(name, v):
    line, log = fit(D, v), fit(np.log(D), v)
    print(f"{name:16s} V = {np.round(v, 3)}   drop per cm = {np.round(-np.diff(v), 3)}")
    print(f"{'':16s} line: slope {line[1]:.4f} V/cm, R2 {line[2]:.4f}, RMSE {1e3*line[3]:.0f} mV   |   "
          f"log: b {log[1]:.4f} V, R2 {log[2]:.4f}, RMSE {1e3*log[3]:.0f} mV")


table = HERE / "results/square/comparison_points.csv"
phi = {r["point_id"]: float(r["phi_exact"]) for r in csv.DictReader(open(table))}
report("ideal", 5.075 * np.array([phi[f"P{i:02d}"] for i in range(1, 7)]))
for f in sorted((HERE / "../experiment/raw_data").glob("*_trial*.csv")):
    v = np.array([float(r["V_volt"]) for r in csv.DictReader(open(f))])[:24].reshape(4, 6)
    report(f.stem[-6:] + " mean", v.mean(axis=0))
    for side, row in zip(("right", "top", "left", "bottom"), v):
        report(f"  {side}", row)
