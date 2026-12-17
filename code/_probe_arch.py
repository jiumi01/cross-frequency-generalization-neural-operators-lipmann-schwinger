"""The three locators applied to the architecture controls, so §VI can say what
an architecture change does to the transition without typing numbers.

The submitted version wrote "the smaller U-Net still changes across the edge by
0.146", an absolute increment, and §II-B/§VI-B elsewhere said no architecture
but the FNO steps.  A reviewer read the two statements against each other and
found a contradiction, which it is.  What the archives show is neither: the
U-Net has a transition that is spread over four units of f rather than
concentrated in one quarter-unit, so its edge ratio is 1.26 against the FNO's
5.57 and its f* never fires inside the tested range.

Prints, per arm: r_edge, r1, the three locators, and the node at which the arm
first exceeds 90% of its own plateau (a ramp width is the honest descriptor when
the edge ratio is near one).
"""
import json
import os

import numpy as np

import locators as L

ARMS = [("base_unet_a025", "0.25"), ("pmatch_unet_a025", "0.25"),
        ("base_don_a025", "0.25"), ("film_a025", "0.25"),
        ("main_fno_a025", "0.25"), ("tune300_a025", "0.25"),
        ("base_unet_a100", "1.00"), ("pmatch_unet_a100", "1.00"),
        ("base_don_a100", "1.00"), ("main_fno_a100", "1.00")]


def at(f, e, x):
    return float(e[int(np.argmin(np.abs(f - x)))])


def main():
    L.CONTRAST = "0.25"
    print("%-20s %-5s %6s %6s %6s  %-8s %-6s %-11s %6s" %
          ("arm", "v", "in", "f4", "f12", "f*", "onset", "step", "90%"))
    for pref, sw in ARMS:
        L.CONTRAST = sw
        got = L.load_curve(pref)
        if got is None:
            print("%-20s missing" % pref)
            continue
        f, e, meta = got
        edge = 4.0
        plat = e[f > edge + 1.0].mean()
        r_edge = at(f, e, 4.25) / at(f, e, 4.0)
        r1 = at(f, e, 5.0) / at(f, e, 4.0)
        i90 = next((float(f[i]) for i in range(len(f))
                    if e[i] > 0.9 * plat and f[i] > edge), None)
        loc = (L.loc_fstar(f, e, edge), L.loc_onset(f, e, edge),
               L.loc_step(f, e, edge))
        print("%-20s %-5s %6.3f %6.3f %6.3f  %-8s %-6s %-11s %6s  r_edge=%.2f r1=%.2f"
              % (pref, sw, at(f, e, 3.5), at(f, e, 4.0), at(f, e, 12.0),
                 L._fmt(loc[0]), L._fmt(loc[1]), L._fmt(loc[2]), L._fmt(i90),
                 r_edge, r1))


if __name__ == "__main__":
    main()
