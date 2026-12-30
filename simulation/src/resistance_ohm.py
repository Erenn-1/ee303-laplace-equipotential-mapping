"""Paper resistance and adhesive (contact) resistance in ohms.

The 36 voltages alone give only the RATIO of contact to paper resistance. One resistance reading fixes the scale.

A) MAP + one ohmmeter reading R between the copper square and the frame (supply disconnected):
       Rs = R / (R/Rs from contact_model.py),   each part = its voltage share * R
       python resistance_ohm.py map 2 <R in kOhm>
B) STRIP test, independent of the map: strip of width w, copper at both ends, two gaps L1 > L2:
       R(L) = Rs*L/w + 2*rc/w   ->   Rs = w*(R1-R2)/(L1-L2),   rc = w*(R1 - Rs*L1/w)/2
       python resistance_ohm.py strip <w cm> <L1 cm> <R1 kOhm> <L2 cm> <R2 kOhm>
"""
import json
import os
import sys


def from_map(fit, R):
    return {"Rs_kohm_per_sq": R / fit["R_over_Rs"], "inner_contact_kohm": R * fit["share_inner_contact"],
            "paper_kohm": R * fit["share_paper"], "frame_contact_kohm": R * fit["share_frame_contact"],
            "rc_kohm_cm": {k: v * R / fit["R_over_Rs"] for k, v in fit["Lc_cm"].items()}}


def from_strip(w, L1, R1, L2, R2):
    if L1 == L2:
        raise ValueError("the two gaps must differ")
    Rs = w * (R1 - R2) / (L1 - L2)
    rc = (w * R1 - Rs * L1) / 2
    if Rs <= 0 or rc < 0:
        raise ValueError("these readings are not possible for one strip with equal contacts: measure again")
    return {"Rs_kohm_per_sq": Rs, "rc_kohm_cm": rc, "one_contact_kohm": rc / w, "Lc_cm": rc / Rs}


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "map":
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "square", "contact", "contact_fit.json")
        print(json.dumps(from_map(json.load(open(p))[f"2026-12-29_trial{a[1]}"], float(a[2])), indent=1))
    elif len(a) == 6 and a[0] == "strip":
        print(json.dumps(from_strip(*map(float, a[1:])), indent=1))
    else:
        print(__doc__)
