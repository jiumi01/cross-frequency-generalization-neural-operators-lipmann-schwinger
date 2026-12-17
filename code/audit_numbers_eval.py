# -*- coding: utf-8 -*-
"""Independent re-computation of the adverse/anomalous numbers taken from
results/eval_*.json.  This does not import make_results_tex or probe_arms: the
point is to fail if the printed numbers depend on a shared helper.

Definitions follow the manuscript:
  in-band floor: mean over seeds of the mean error at f <= 4
  e4/e5: error at f = 4 / 4.25 on the seed-averaged curve
  plateau: mean error at f >= 6
  f*: first test frequency with error > 6 * e4
  onset: first test frequency with error >= plateau / 2
  step: largest consecutive rise of the seed-averaged curve
"""
import glob
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
V = "0.25"


def load(prefix, contains=None, excludes=("_128", "_g64", "_g128", "_g256",
                                          "_cl0", "_cl1", "_cl2")):
    files = sorted(glob.glob(os.path.join(RES, "eval_%s*.json" % prefix)))
    out = []
    for p in files:
        n = os.path.basename(p)[5:-5]
        if not n.startswith(prefix):
            continue
        if excludes and any(x in n for x in excludes):
            continue
        if contains and not all(x in n for x in contains):
            continue
        out.append((n, json.load(open(p, encoding="utf-8"))))
    return out


def stats(items, v=V):
    fs = np.asarray(items[0][1]["f_test"], float)
    curves, ibs = [], []
    for _, d in items:
        rows = {r["f"]: r["mean"] for r in d["sweep"][v]}
        curves.append([rows.get(float(f), np.nan) for f in fs])
        ibs.append(np.mean([r["mean"] for r in d["sweep"][v]
                            if r["f"] <= 4.0 + 1e-9]))
    M = np.nanmean(np.stack(curves), 0)
    e4 = M[np.isclose(fs, 4.0)][0]
    e425 = M[np.isclose(fs, 4.25)][0]
    fs_ = [float(x) for x in fs]
    fstar = next((f for f, e in zip(fs_, M) if e > 6 * e4), float("nan"))
    onset = next((f for f, e in zip(fs_, M) if e >= 0.5 * np.mean(M[fs >= 6])),
                 float("nan"))
    i = int(np.nanargmax(np.diff(M)))
    return dict(n=len(items), inband=float(np.mean(ibs)), e4=float(e4),
                e425=float(e425), plateau=float(np.mean(M[fs >= 6])),
                ratio=float(e425 / e4), fstar=float(fstar), onset=float(onset),
                step=(fs_[i], fs_[i + 1]))


def fmt(s):
    if isinstance(s, tuple):
        return "%s-%s" % (s[0], s[1])
    if isinstance(s, float):
        return "n/a" if not np.isfinite(s) else "%.4f" % s
    return str(s)


print("=== A. learning rate and schedule (R3-M3) ===")
arms = {
    "lr 3e-4 (3 seeds)": load("lrsweep_a025_lr3e-4_"),
    "lr 1e-3 (3 seeds)": load("main_fno_a025_")[:3],
    "lr 1e-3 (6 seeds)": load("main_fno_a025_"),
    "lr 3e-3 (3 seeds)": load("lrsweep_a025_lr3e-3_"),
    "300 epoch (3 seeds)": load("tune300_a025_"),
}
for tag, it in arms.items():
    st = stats(it)
    print("%-22s n=%d in=%s e4=%s ratio=%s plate=%s f*=%s onset=%s step=%s"
          % (tag, st["n"], fmt(st["inband"]), fmt(st["e4"]), fmt(st["ratio"]),
             fmt(st["plateau"]), fmt(st["fstar"]), fmt(st["onset"]), fmt(st["step"])))
mid3 = stats(arms["lr 1e-3 (3 seeds)"])["inband"]
mid6 = stats(arms["lr 1e-3 (6 seeds)"])["inband"]
e300 = stats(arms["300 epoch (3 seeds)"])["inband"]
print("300 epoch gain vs 55 epoch = %.2f%%" % (100 * (1 - e300 / mid6)))

print("\n=== B. in-band dip by contrast (R1-3b) ===")
for v, pref in (("0.25", "main_fno_a025_"), ("0.50", "main_fno_a050_"),
                ("1.00", "main_fno_a100_")):
    it = load(pref)
    per = []
    for _, d in it:
        r = {x["f"]: x["mean"] for x in d["sweep"][v]}
        per.append(100.0 * (r[3.5] / r[2.5] - 1.0))
    print("v=%s  step(2.5->3.5)=%s%%  seeds down=%d/%d"
          % (v, ", ".join("%+.1f" % x for x in per), sum(x < 0 for x in per),
             len(per)))

print("\n=== C. mechanism and architecture locators ===")
for tag, pref in (("nof", "nof_fno_a025_"), ("nonorm", "nonorm_fno_a025_"),
                  ("FiLM", "film_a025_"), ("U-Net", "base_unet_a025_"),
                  ("param-matched U-Net", "pmatch_unet_a025_"),
                  ("DeepONet", "base_don_a025_"),
                  ("width 64", "cap_w64_a025_"), ("width 96", "cap_w96_a025_")):
    it = load(pref)
    if not it:
        print(tag, "NO DATA"); continue
    st = stats(it)
    print("%-20s n=%d in=%s e4=%s ratio=%s plate=%s f*=%s onset=%s step=%s"
          % (tag, st["n"], fmt(st["inband"]), fmt(st["e4"]), fmt(st["ratio"]),
             fmt(st["plateau"]), fmt(st["fstar"]), fmt(st["onset"]), fmt(st["step"])))

print("\n=== D. mode budget ladder: f* truly undefined for M<=4? ===")
for m in range(1, 9):
    it = load("mode_m%02d_" % m)
    if not it:
        continue
    st = stats(it)
    print("M=%-2d in=%s plateau=%s e4=%s 6e4=%s f*=%s"
          % (m, fmt(st["inband"]), fmt(st["plateau"]), fmt(st["e4"]),
             fmt(6 * st["e4"]), fmt(st["fstar"])))

print("\n=== E. data ladder and per-doubling factors ===")
floors = []
for pref in ("ndata_n01536_", "ndata_n03072_", "ndata_n06144_", "main_fno_a025_"):
    st = stats(load(pref))
    floors.append(st["inband"])
print("floors:", ", ".join("%.4f" % x for x in floors))
print("factors:", ", ".join("%.2f" % (a / b) for a, b in zip(floors, floors[1:])))

print("\n=== F. compromise / constant gamma arms ===")
for tag, pref in (("baseline a025", "main_fno_a025_"),
                  ("compensated g10", "gamma_g10_"), ("gamma g02", "gamma_g02_")):
    it = load(pref)
    if not it:
        print(tag, "NO DATA"); continue
    st = stats(it)
    print("%-18s n=%d in=%s e4=%s ratio=%s plate=%s onset=%s step=%s"
          % (tag, st["n"], fmt(st["inband"]), fmt(st["e4"]), fmt(st["ratio"]),
             fmt(st["plateau"]), fmt(st["onset"]), fmt(st["step"])))

print("\n=== G. non-eval archive: c1 compensation arm (18.47) ===")
c1 = json.load(open(os.path.join(RES, "c1_verdict.json"), encoding="utf-8"))
for k in ("baseline", "compensated"):
    a = c1["arms"][k]
    print("%-12s run=%-12s e4=%.6f e5=%.6f e5/e4=%.4f e425/e4=%.4f"
          % (k, a["run"], a["e4"], a["e5"], a["ratio"], a["jump"]))
print("gamma_test = %.4f .. %.4f; c1 ratio is NOT the fixed gamma=0.10 arm"
      % (c1["verdict"]["gamma_test_lo"], c1["verdict"]["gamma_test_hi"]))

print("\n=== H. non-eval archive: BH-FDR counts ===")
fd = json.load(open(os.path.join(RES, "fdr_control.json"), encoding="utf-8"))
for k, fam in fd["families"].items():
    raw = sum(1 for r in fam["rows"] if float(r.get("p", 1.0)) < fd["alpha"])
    print("%-22s n=%d raw_sig=%d BH_reject=%d lost=%d"
          % (k, fam["n"], raw, fam["n_reject"], fam["n_lost"]))

print("\n=== I. non-eval archive: Bax head comparison ===")
bx = json.load(open(os.path.join(RES, "bax_read.json"), encoding="utf-8"))
for k, a in bx["arms"].items():
    print("%s verdict=%s bax_in=%.6f bax_plat=%.6f main_in=%.6f main_plat=%.6f"
          % (k, bx["verdicts"][k], a["bax"]["in_band"], a["bax"]["plateau"],
             a["main"]["in_band"], a["main"]["plateau"]))

print("\n=== J. non-eval archive: grid half-cell separation ===")
g3 = json.load(open(os.path.join(RES, "grid_conv_three.json"), encoding="utf-8"))
gc = json.load(open(os.path.join(RES, "grid_conv_collocated.json"), encoding="utf-8"))
for key in ("ref_0.25", "ref_1.00"):
    r3 = next(r for r in g3[key]["rows"] if r["f"] == 12)
    rc = next(r for r in gc[key]["rows"] if r["f"] == 12)
    print("%-9s f=12 block d64v256=%.4f collocated d64v256=%.4f"
          % (key, r3["d64v256"], rc["d64v256"]))
ax = json.load(open(os.path.join(RES, "resubmit_gridcheck_axial_v025.json"),
                    encoding="utf-8"))
for f in (4, 12):
    row = next(r for r in ax["rows"] if r["f"] == f)
    print("axial f=%-2d k h/2=%.4f block|block|psi=%.4f collocated floor cell=%s"
          % (f, row["kh_over_2"], row["cells"]["block|block|psi"]["d64v256"],
             min(float(v["d64v256"]) for k, v in row["cells"].items()
                 if k.startswith("point|"))))

print("\n=== K. non-eval archive: signed correlation decomposition ===")
ce = json.load(open(os.path.join(RES, "corr_energy.json"), encoding="utf-8"))
for k in ("signed", "absalign", "proj"):
    vals = {f: ce[k][f] for f in ("4.25", "5", "8", "12")}
    print("%-9s %s" % (k, ", ".join("%s=%+.4f" % (f, v)
                                   for f, v in vals.items())))
print("Negative signed alignment/projection at f>=5 is expected: the paper "
      "declares Eq.(14) quantities signed and prints |alignment| separately.")

print("\n=== L. generated macro spot check ===")
GM = os.path.join(ROOT, "paper", "en", "gen_macros.tex")
if os.path.exists(GM):
    txt = open(GM, encoding="utf-8").read()
    for k in ("NDataInList", "NDataLastDoubling", "NDataSizeFactor",
              "SubBandFstarList", "CondBaseRatio", "CondCompRatio",
              "FdrMarmN", "FdrMarmRawSig", "FdrMarmLost",
              "CorrAlignOut", "CorrProjOut"):
        m = re.search(r"\\newcommand\{\\" + k + r"\}\{([^}]*)\}", txt)
        print("%-20s %s" % (k, m.group(1) if m else "MISSING"))
else:
    print("gen_macros.tex not found at", GM)
