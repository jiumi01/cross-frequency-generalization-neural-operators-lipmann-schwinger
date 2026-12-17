# Author: Longgang Wang
"""Read the three locators off every seed-mean curve, for the R1-5/R3-Q1 arms.

Reports, per arm: in-band floor (mean over f <= 4), plateau (mean over the
nodes above the band edge by more than one), the two ratios the paper quotes
(r_edge at 4.25, r1 at 5), and the three boundary locators.  Used to decide
whether the step survives removal of the frequency channel.
"""
import numpy as np
import locators as L


def at(f, e, x):
    return float(e[np.argmin(np.abs(f - x))])


for p in ["main_fno_a025", "nof_fno_a025", "nonorm_fno_a025"]:
    r = L.locators(p)
    if r is None:
        print("%-18s no curve" % p)
        continue
    f, e, meta = L.load_curve(p)
    print("%-18s inband=%.4f plat=%.4f  r_edge=%.2f  r1=%.2f  "
          "fstar=%s onset=%s step=%s  params=%s"
          % (p, r["inband"], r["plateau"], at(f, e, 4.25) / at(f, e, 4.0),
             at(f, e, 5.0) / at(f, e, 4.0), L._fmt(r["fstar"]),
             L._fmt(r["onset"]), L._fmt(r["step"]), meta["params"]))
