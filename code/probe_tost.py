# -*- coding: utf-8 -*-
"""TOST equivalence test for the arm that carries the paper's no-effect claim.

Why this object
---------------
The manuscript states that "2.6x more parameters leave the floor within
CapInBandDelta% of the reference ... the difference remains unresolved against
the seed spread and is read as no demonstrated gain, not as equality."  That
sentence belongs to the capacity arm (cap_w64_a025, 8 seeds) measured against
the reference (main_fno_a025, 8 seeds), so that is the pair the equivalence
test must use: a no-effect claim, with n=8 and a per-seed spread.  Running
TOST on arms that already carry a strong effect would be the wrong object and
would invite the reviewer to say so.

Two margins are computed
------------------------
1. paper_margin -- the tolerance the paper already states (CapInBandDelta
   percent of the reference floor).  Reported for completeness, but it is
   derived from the observed difference and is therefore circular if used as
   the equivalence width.
2. practical_margin -- an absolute 0.01 in relative L2, about 11% of the
   0.092 reference floor.  This is the analysis margin reported in the
   manuscript (Table 5).  It was specified in the analysis script after the
   capacity arm had been evaluated, so it is an analysis choice, not a
   dated pre-registration.

Decision rule
-------------
Two one-sided Welch t-tests.  If the 90% CI of the difference lies inside
(-delta, +delta), equivalence is demonstrated at alpha=0.05; otherwise no
equivalence claim is made, which stays consistent with the paper's "no
demonstrated gain, not equality" wording.

Reads only archived evaluation records; trains nothing.

    python code/probe_tost.py
"""
import glob
import json
import os
import re

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SRC = os.path.join(ROOT, "paper", "en")

V_KEY = "0.25"     # contrast key, same as make_results_tex.inband()
F_MAX = 4.0       # in-band edge, same as common.F_TRAIN
PRACTICAL_DELTA = 0.01   # analysis margin in relative L2 (no dated pre-registration)


def inband(path, v=V_KEY, fmax=F_MAX):
    """Mean of the per-frequency error over the in-band nodes.

    The v key and the band edge must match the generator exactly; taking the
    first numeric key of the sweep instead silently picks the weak contrast
    0.05 and yields a number that does not match the manuscript.
    """
    d = json.load(open(path, encoding="utf-8"))
    rows = {r["f"]: r["mean"] for r in d["sweep"][v]}
    return float(np.mean([e for f, e in rows.items() if f <= fmax]))


def arm(prefix):
    files = sorted(glob.glob(os.path.join(RES, "eval_%s*.json" % prefix)))
    if not files:
        raise SystemExit("no evaluation records for %s" % prefix)
    return np.array([inband(f) for f in files])


def tost(a, b, delta):
    """Two one-sided Welch t-tests for b - a inside (-delta, +delta)."""
    na, nb = len(a), len(b)
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = np.sqrt(va / na + vb / nb)
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    diff = mb - ma
    t1 = (diff + delta) / se
    t2 = (delta - diff) / se
    tc = stats.t.ppf(0.95, df)
    p_eq = max(1 - stats.t.cdf(t1, df), 1 - stats.t.cdf(t2, df))
    lo, hi = diff - tc * se, diff + tc * se
    return dict(
        ref_mean=round(float(ma), 6), ref_sd=round(float(np.sqrt(va)), 6),
        cap_mean=round(float(mb), 6), cap_sd=round(float(np.sqrt(vb)), 6),
        n_ref=na, n_cap=nb,
        delta_abs=round(float(delta), 6),
        diff_cap_minus_ref=round(float(diff), 6),
        se=round(float(se), 6), df=round(float(df), 3),
        ci90=[round(float(lo), 6), round(float(hi), 6)],
        tost_p=round(float(p_eq), 6),
        equivalent=bool(p_eq < 0.05),
        ci_inside_margin=bool(lo > -delta and hi < delta),
        alpha=0.05,
    )


cap = arm("cap_w64_a025_s")
ref = arm("main_fno_a025_s")

txt = open(os.path.join(SRC, "gen_macros.tex"), encoding="utf-8").read()
m = re.search(r"\\newcommand\{\\CapInBandDelta\}\{([^}]+)\}", txt)
if not m:
    raise SystemExit("CapInBandDelta macro missing")
delta_rel = float(m.group(1))                 # percent of the reference floor
delta_paper = delta_rel / 100.0 * ref.mean()  # absolute margin

paper = tost(ref, cap, delta_paper)
paper["arm_no_effect"] = "capacity width-64 vs reference"
paper["delta_rel_pct"] = delta_rel
paper["delta_basis"] = "paper-stated tolerance = CapInBandDelta percent of the reference floor"

practical = tost(ref, cap, PRACTICAL_DELTA)
practical["arm_no_effect"] = "capacity width-64 vs reference"
practical["delta_rel_pct"] = delta_rel
practical["delta_basis"] = ("analysis margin = 0.01 absolute relative L2 "
                            "(about 11% of the reference floor); no dated pre-registration")

out = os.path.join(RES, "tost_capacity.json")
json.dump(dict(paper_margin=paper, practical_margin=practical),
          open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

print(json.dumps(paper, indent=2, ensure_ascii=False))
print("--- practical margin (%.3f) ---" % PRACTICAL_DELTA)
print(json.dumps({k: practical[k] for k in
                  ("delta_abs", "delta_basis", "ci90", "tost_p", "equivalent",
                   "ci_inside_margin")}, indent=2, ensure_ascii=False))
print("wrote", out)
