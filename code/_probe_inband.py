"""Per-node in-band curve, per arm, seed mean and per-seed, so the paper can
state exactly what the in-band behaviour is instead of asserting monotonicity.

The reviewer (R1-3b / R3-M3) read Supplementary Table 4 and saw 0.412 -> 0.307
at v=1.00, i.e. a fall, against the manuscript's "the rise is monotone at the
four discrete in-band test frequencies".  One of the two is wrong.  This prints
the numbers both ways: seed-mean curve, and the per-seed curves, so a claim can
be tied to what is actually monotone (seed mean or individual runs) and to how
large the non-monotone steps are relative to the seed spread.
"""
import json
import glob
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

ARMS = {
    "0.25": "main_fno_a025",
    "0.50": "main_fno_a050",
    "1.00": "main_fno_a100",
}
NODES = [1.5, 2.5, 3.5, 4.0]


def main():
    c = {}
    for vmax, pref in ARMS.items():
        for p in sorted(glob.glob(os.path.join(RES, "eval_%s_s*.json" % pref))):
            d = json.load(open(p, encoding="utf-8"))
            rows = d.get("sweep", {}).get(vmax)
            if not rows:
                continue
            f = np.array([r["f"] for r in rows], float)
            e = np.array([r["mean"] for r in rows], float)
            c.setdefault(vmax, []).append((os.path.basename(p), f, e))

    for vmax, runs in c.items():
        f = runs[0][1]
        idx = [int(np.argmin(np.abs(f - x))) for x in NODES]
        print("\n### v=%.2f   n_seeds=%d" % (float(vmax), len(runs)))
        M = np.stack([r[2][idx] for r in runs])
        for k, x in enumerate(NODES):
            vals = M[:, k]
            print("  f=%.2f  seedmean=%.4f  sd=%.4f  per-seed=%s"
                  % (x, vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0,
                     " ".join("%.4f" % v for v in vals)))
        mean = M.mean(0)
        d = np.diff(mean)
        print("  mean steps:", " ".join("%+.4f" % x for x in d))
        print("  monotone(seed mean)=%s   n_seeds_monotone=%d/%d"
              % (bool((d > 0).all()),
                 sum(bool((np.diff(m) > 0).all()) for m in M), len(M)))
        rel = np.abs(d) / mean[:-1]
        print("  relative steps:", " ".join("%+.3f" % x for x in rel))
        print("  max |step|/inband = %.3f, seed sd/mean in band = %.3f"
              % (np.abs(d).max() / mean.min(),
                 (M.std(0, ddof=1) / mean).mean() if len(M) > 1 else 0.0))


if __name__ == "__main__":
    main()
