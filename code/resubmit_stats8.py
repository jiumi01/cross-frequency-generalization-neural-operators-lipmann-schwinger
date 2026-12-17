# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""R3.M6: eight-seed paired statistics with TOST and Benjamini-Hochberg.

The primary endpoints are the two boundary locators questioned by the reviewer:
the half-plateau onset and the midpoint of the largest-step interval.  Their
TOST margin is one test-node spacing, 0.25 in f.  The in-band mean is a separate
secondary family with a margin of five percent of the paired reference level.
No comparison mixes best validation error with test-set error.

Run: python code/resubmit_stats8.py
"""
import os
import sys
import json
import math
import itertools

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from locators import loc_onset, loc_step, loc_fstar

REF = "main_fno_a025"
LOCATOR_MARGIN = 0.25
INBAND_MARGIN_FRACTION = 0.05
COMPARISONS = [
    ("capacity width 64 vs reference", "cap_w64_a025", REF),
    ("capacity width 96 vs reference", "cap_w96_a025", REF),
    ("mode budget 2 vs reference 20", "mode_m02", REF),
    ("mode budget 8 vs reference 20", "mode_m08", REF),
    ("data 1536 vs reference 12288", "ndata_n01536", REF),
    ("data 3072 vs reference 12288", "ndata_n03072", REF),
    ("data 6144 vs reference 12288", "ndata_n06144", REF),
    ("no frequency channel vs reference", "nof_fno_a025", REF),
    ("no normalisation vs reference", "nonorm_fno_a025", REF),
]
ARM_PREFIXES = [REF] + [a for _, a, _ in COMPARISONS]


def curve(name):
    """Return the shared test curve; full and M6-only archives use one schema."""
    for tag in ("eval_", "m6_curve_"):
        p = os.path.join(C.RES, "%s%s.json" % (tag, name))
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        row = d.get("sweep", {}).get("0.25")
        if not row or d.get("n") != 200:
            continue
        f = np.asarray([r["f"] for r in row], dtype=float)
        e = np.asarray([r["mean"] for r in row], dtype=float)
        ib = [r["mean"] for r in d.get("in_band", [])
              if abs(r.get("vmax", -1) - 0.25) < 1e-12]
        if ib:
            return f, e, float(ib[0]), tag[:-1]
    return None


def signflip(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    obs = abs(d.mean())
    cnt = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if abs((d * np.asarray(signs)).mean()) >= obs - 1e-15:
            cnt += 1
    return cnt / (2 ** n), 2.0 ** (1 - n)


def tost(d, margin):
    d = np.asarray(d, dtype=float)
    n = len(d)
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    if se == 0:
        return (0.0 if abs(m) < margin else 1.0), m, sd
    p_lower = 1 - stats.t.cdf((m + margin) / se, n - 1)
    p_upper = 1 - stats.t.cdf((margin - m) / se, n - 1)
    return float(max(p_lower, p_upper)), m, sd


def bh(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(q, 1.0)
    return out


def paired_values(a, b, endpoint):
    av, bv, seeds = [], [], []
    for seed in range(8):
        ca, cb = curve("%s_s%d" % (a, seed)), curve("%s_s%d" % (b, seed))
        if ca is None or cb is None:
            continue
        fa, ea, ia, _ = ca
        fb, eb, ib, _ = cb
        if not np.array_equal(fa, fb):
            continue
        if endpoint == "onset":
            va, vb = loc_onset(fa, ea, 4.0), loc_onset(fb, eb, 4.0)
        elif endpoint == "step_midpoint":
            sa, sb = loc_step(fa, ea, 4.0), loc_step(fb, eb, 4.0)
            va = None if sa is None else float(np.mean(sa))
            vb = None if sb is None else float(np.mean(sb))
        elif endpoint == "fstar":
            va, vb = loc_fstar(fa, ea, 4.0), loc_fstar(fb, eb, 4.0)
        elif endpoint == "inband_mean":
            va, vb = ia, ib
        else:
            raise ValueError(endpoint)
        if va is None or vb is None:
            continue
        av.append(float(va)); bv.append(float(vb)); seeds.append(seed)
    return av, bv, seeds


def main():
    rows, pending = [], []
    endpoints = (("boundary_locators", "onset", LOCATOR_MARGIN),
                 ("boundary_locators", "step_midpoint", LOCATOR_MARGIN),
                 ("inband_secondary", "inband_mean", None))
    for label, a, b in COMPARISONS:
        for family, endpoint, fixed_margin in endpoints:
            av, bv, seeds = paired_values(a, b, endpoint)
            if len(seeds) != 8:
                pending.append(dict(comparison=label, endpoint=endpoint,
                                    seeds=seeds, missing=[s for s in range(8)
                                                         if s not in seeds]))
                print("[pending] %-40s %-14s seeds=%s" %
                      (label, endpoint, seeds), flush=True)
                continue
            d = np.asarray(av) - np.asarray(bv)
            p, floor = signflip(d)
            margin = fixed_margin
            if margin is None:
                margin = INBAND_MARGIN_FRACTION * abs(float(np.mean(bv)))
            pt, mean_diff, sd_diff = tost(d, margin)
            rec = dict(comparison=label, family=family, endpoint=endpoint,
                       n=8, seeds=seeds, arm_values=av, reference_values=bv,
                       differences=d.tolist(), mean_diff=mean_diff,
                       sd_diff=sd_diff, margin=float(margin), p_signflip=p,
                       p_floor=floor, p_tost=pt, equivalent=bool(pt < 0.05),
                       significant=bool(p < 0.05))
            rows.append(rec)
            print("%-40s %-14s diff=%+.5f p=%.4f TOST=%.4f" %
                  (label, endpoint, mean_diff, p, pt), flush=True)
    for family in sorted({r["family"] for r in rows}):
        group = [r for r in rows if r["family"] == family]
        q = bh([r["p_signflip"] for r in group])
        for r, qq in zip(group, q):
            r["q_BH"] = float(qq)
            r["significant_BH"] = bool(qq < 0.05)
    out = dict(task="M6 eight-seed paired boundary statistics", alpha=0.05,
               locator_margin=LOCATOR_MARGIN,
               inband_margin_fraction=INBAND_MARGIN_FRACTION,
               n_comparisons=len(COMPARISONS), n_tests=len(rows),
               rows=rows, pending=pending)
    C.save_json(out, os.path.join(C.RES, "resubmit_stats8.json"))
    print("wrote results/resubmit_stats8.json with %d tests and %d pending" %
          (len(rows), len(pending)))


if __name__ == "__main__":
    main()
