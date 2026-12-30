"""Planned probe positions for the square electrodes (simulation tables, CSV sheets, processing).

Coordinates about the common centre, x to the right, y up. Every point is the middle of a printed
1 cm cell of the conductive paper (x and y are odd multiples of 5 mm), so the probe always lands on
plain black paper and never on the printed crosses or axis lines.

P01-P24  "arm" points: 6 distances on each side of the square, 5 mm beside the axis
P25-P36  "diagonal" points: 3 distances towards each corner
Rotating the pattern by 90 degrees maps it onto itself, so each group of four must read the same phi.
"""
A_M = 0.02        # half-side of the inner square [m]  (side 4 cm)
B_M = 0.09        # centre -> inner edge of the outer frame [m]  (inner side 18 cm)
OFFSET_M = 0.005
ARM_M = (0.025, 0.035, 0.045, 0.055, 0.065, 0.075)
DIAG_M = (0.035, 0.055, 0.075)
SIDES = ("right", "top", "left", "bottom")
CORNERS = ("top-right", "top-left", "bottom-left", "bottom-right")


def _rot(x, y, k):
    for _ in range(k):
        x, y = -y, x
    return round(x, 6) + 0.0, round(y, 6) + 0.0


def measurement_points():
    """List of dicts: point_id, group, direction, d_m, x_m, y_m."""
    pts = []
    for k in range(4):
        for d in ARM_M:
            x, y = _rot(d, OFFSET_M, k)
            pts.append({"point_id": f"P{len(pts)+1:02d}", "group": f"arm_{d*1000:.0f}mm",
                        "direction": SIDES[k], "d_m": d, "x_m": x, "y_m": y})
    for k in range(4):
        for d in DIAG_M:
            x, y = _rot(d, d, k)
            pts.append({"point_id": f"P{len(pts)+1:02d}", "group": f"diag_{d*1000:.0f}mm",
                        "direction": CORNERS[k], "d_m": d, "x_m": x, "y_m": y})
    return pts


def by_id():
    return {p["point_id"]: p for p in measurement_points()}
