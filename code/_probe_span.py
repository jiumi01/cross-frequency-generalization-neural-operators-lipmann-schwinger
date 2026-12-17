"""Contrast-resolved in-band span versus edge rise, so the sentence "the in-band
variation is small against the edge rise" can be stated with its actual
per-contrast numbers instead of one pooled factor.

Prints, per contrast: in-band max/min over the four nodes, r_edge, r1, and the
ratio between them.  The point is that the comparison is favourable at every
contrast but by very different factors, and at v=1.00 the in-band span is
1.3x while r1 is 3.4x -- close enough that the paper has to quote both numbers
rather than assert "an order of magnitude".
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
ARMS = {"0.25": "main_fno_a025", "0.50": "main_fno_a050", "1.00": "main_fno_a100"}
NODES = [1.5, 2.5, 3.5, 4.0]


def curve(vmax, pref):
    es = []
    for p in sorted(glob.glob(os.path.join(RES, "eval_%s_s*.json" % pref))):
        d = json.load(open(p, encoding="utf-8"))
        rows = d["sweep"][vmax]
        es.append(np.array([r["mean"] for r in rows], float))
    f = np.array([r["f"] for r in rows], float)
    return f, np.mean(es, 0), np.std(es, 0, ddof=1)


def main():
    for vmax, pref in ARMS.items():
        f, e, sd = curve(vmax, pref)
        at = lambda x: float(e[np.argmin(np.abs(f - x))])
        band = [at(x) for x in NODES]
        span = max(band) / min(band)
        r_edge = at(4.25) / at(4.0)
        r1 = at(5.0) / at(4.0)
        print("v=%s  inband %.4f..%.4f  span=%.2fx  r_edge=%.2f  r1=%.2f"
              "  r1/span=%.2f  r_edge/span=%.2f"
              % (vmax, min(band), max(band), span, r_edge, r1, r1 / span,
                 r_edge / span))
        print("      nodes:", " ".join("%.4f" % x for x in band),
              "  seed sd/mean=%.3f" % float((sd[np.array([int(np.argmin(np.abs(f - x))) for x in NODES])] / np.array(band)).mean()))


if __name__ == "__main__":
    main()
