"""Edge segment of every contrast arm, so the claim "the largest step occupies
f=4.00->4.25 at every contrast" can be checked instead of asserted.

At v=1.00 the largest step sits at 4.75->5.00, not at the edge: the curve rises
in two stages there.  The sentence in §VI-A therefore has to be qualified, and
this prints the segment that decides how.
"""
import numpy as np

import locators as L

for pref, sw in [("main_fno_a005", "0.05"), ("main_fno_a010", "0.10"),
                 ("main_fno_a025", "0.25"), ("main_fno_a050", "0.50"),
                 ("main_fno_a100", "1.00")]:
    L.CONTRAST = sw
    got = L.load_curve(pref)
    if got is None:
        print(pref, "missing")
        continue
    f, e, _ = got
    i0 = int(np.where(np.abs(f - 4.0) < 1e-9)[0][0])
    i1 = int(np.where(np.abs(f - 6.0) < 1e-9)[0][0])
    seg = " ".join("%g:%.3f" % (f[i], e[i]) for i in range(i0, i1 + 1))
    d = np.diff(e[i0:i1 + 1])
    k = int(np.argmax(d))
    print("v=%s  %s" % (sw, seg))
    print("      largest segment step at %.2f->%.2f (%.3f); step at 4.00->4.25 = %.3f"
          % (f[i0 + k], f[i0 + k + 1], d[k], d[0]))
