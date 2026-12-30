"""Write the empty measurement sheets for the square electrodes (no measured values).

  measurement_template_square.csv          36 points, one repeat, comma separated
  measurement_forms_square/session1_main_measurement.csv      3 x 36 rows in random order (fixed seed), ';' + decimal comma
  measurement_forms_square/half_voltage_scan.csv 3 x P01-P06 at half voltage
Refuses to overwrite existing files.  Usage: python make_square_templates.py [experiment_dir]
"""
import csv
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import square_plan as sp  # noqa: E402

COLUMNS = ["point_id", "repeat", "x_m", "y_m", "V_measured_V", "V_source_V", "V_inner_electrode_V",
           "meter_model", "meter_range", "meter_resolution_V", "date", "time", "medium",
           "temperature_C", "notes"]
SEED = 303


def order(ids, repeats=3, seed=SEED):
    """Each repeat visits all points in a new random order."""
    rng, out = random.Random(seed), []
    for rep in range(1, repeats + 1):
        o = list(ids)
        rng.shuffle(o)
        out += [(i, rep) for i in o]
    return out


def _write(path, rows, excel_tr):
    if os.path.exists(path):
        print("exists, not overwritten:", path)
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig" if excel_tr else "utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, restval="", delimiter=";" if excel_tr else ",",
                           extrasaction="ignore")
        w.writeheader()
        for r in rows:
            if excel_tr:
                r = {**r, "x_m": str(r["x_m"]).replace(".", ","), "y_m": str(r["y_m"]).replace(".", ",")}
            w.writerow(r)
    print("written", path)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "experiment")
    P = sp.by_id()
    _write(os.path.join(out, "measurement_template_square.csv"), [{**p, "repeat": 1} for p in P.values()], False)
    f = os.path.join(out, "measurement_forms_square")
    _write(os.path.join(f, "session1_main_measurement.csv"), [{**P[i], "repeat": k} for i, k in order(P)], True)
    _write(os.path.join(f, "half_voltage_scan.csv"),
           [{**P[i], "repeat": k} for i, k in order([f"P{n:02d}" for n in range(1, 7)])], True)


if __name__ == "__main__":
    main()
