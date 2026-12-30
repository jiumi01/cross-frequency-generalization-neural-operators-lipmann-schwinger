# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""Crossed spatial-statistics test at v_max = 0.25 (review round 9).

The two further correlation-length families (0.06 and 0.24) were trained on the
band [1, 4] and previously scored only on media drawn from the family each was
trained on.  `results/crossed_cl12/` holds their re-evaluation on the COMMON
test set (correlation length 0.12, seed base 50000, the same 200 paired media
at every frequency as the reference arm).  This script puts the three arms on
that common test set side by side, seed-paired (seeds 0, 1, 2):

  eps_in   mean error over the in-band nodes (f <= 4), per seed then mean
  r1       eps(5) / eps(4), per seed then mean
  plateau  mean error over f >= 6, per seed then mean
  ratio    plateau / paired trivial-baseline plateau on the same test set
  f*, onset, step   the three locators of code/locators.py, read from the
           seed-mean curve with the training edge 4.0

Medium descriptors of the three training families (marginal distribution and
radial power spectrum) are computed in code/analyze_medium_stats.py.

Writes
  results/crossint_verdict.json
  paper/en/gen_crossint.tex          macros quoted by the main text
  paper/en/gen_tab_crossint.tex      main-text table (full float)
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C
import locators as L

ROOT = C.ROOT
RES = C.RES
VMAX = "0.25"
SEEDS = (0, 1, 2)
F_EDGE, F_IN, F_ONE, F_PLAT = 4.0, 4.0, 5.0, 6.0

# tag, correlation length, directory under results/, run prefix
ARMS = [
    ("Mid", "0.12", RES, "main_fno_a025"),
    ("Broad", "0.06", os.path.join(RES, "crossed_cl12"),
     "main_fno_a025_cl06"),
    ("Narrow", "0.24", os.path.join(RES, "crossed_cl12"),
     "main_fno_a025_cl24"),
]


def load_curve(directory, prefix, seed):
    path = os.path.join(directory, "eval_%s_s%d.json" % (prefix, seed))
    d = json.load(open(path, encoding="utf-8"))
    assert d.get("n") == 200, (path, d.get("n"))
    rows = d["sweep"][VMAX]
    f = np.array([r["f"] for r in rows], float)
    e = np.array([r["mean"] for r in rows], float)
    return f, e, d


def baseline_plateau():
    d = json.load(open(os.path.join(RES, "triv_paired.json"),
                       encoding="utf-8"))["data"][VMAX]
    vals = []
    for k, v in d.items():
        if k.startswith("f=") and float(k[2:]) >= F_PLAT - 1e-9:
            vals.extend(v)
    return float(np.mean(vals))


def arm_stats(directory, prefix):
    curves = [load_curve(directory, prefix, s) for s in SEEDS]
    f = curves[0][0]
    for ff, _, _ in curves:
        assert np.allclose(ff, f), "test grids differ between seeds"
    E = np.mean([c[1] for c in curves], axis=0)

    r1_seed, in_seed, pl_seed, edge_seed = [], [], [], []
    for _, e, _ in curves:
        by_f = {round(float(x), 4): float(y) for x, y in zip(f, e)}
        r1_seed.append(by_f[F_ONE] / by_f[F_EDGE])
        in_seed.append(float(e[f <= F_IN + 1e-9].mean()))
        pl_seed.append(float(e[f >= F_PLAT - 1e-9].mean()))
        edge_seed.append(by_f[F_EDGE])

    def mean_sd(v):
        v = np.asarray(v, float)
        return (float(v.mean()),
                float(v.std(ddof=1)) if len(v) > 1 else 0.0)

    fstar = L.loc_fstar(f, E, F_EDGE)
    onset = L.loc_onset(f, E, F_EDGE)
    step = L.loc_step(f, E, F_EDGE)
    # every seed returns the same locators: the node grid is discrete and the
    # three seeds are close, so this is asserted rather than assumed
    per_seed_fstar = [L.loc_fstar(c[0], c[1], F_EDGE) for c in curves]
    per_seed_onset = [L.loc_onset(c[0], c[1], F_EDGE) for c in curves]
    per_seed_step = [L.loc_step(c[0], c[1], F_EDGE) for c in curves]
    return dict(
        fstar=fstar, onset=onset, step=list(step),
        fstar_seeds=per_seed_fstar, onset_seeds=per_seed_onset,
        step_seeds=[list(s) for s in per_seed_step],
        edge=mean_sd(edge_seed), r1=mean_sd(r1_seed),
        inband=mean_sd(in_seed), plateau=mean_sd(pl_seed),
    )


def build():
    base = baseline_plateau()
    out = {"contrast": VMAX, "seeds": list(SEEDS),
           "baseline_plateau": base, "arms": {}}
    for tag, ell, directory, prefix in ARMS:
        st = arm_stats(directory, prefix)
        st["ell"] = ell
        st["ratio"] = st["plateau"][0] / base
        st["ratio_sd"] = st["plateau"][1] / base
        out["arms"][tag] = st
    return out


def emit_tex(out):
    B = chr(92)
    A = out["arms"]

    def m(tag, key, nd):
        val = A[tag][key]
        if isinstance(val, (tuple, list)):
            val = val[0]
        return "%.*f" % (nd, val)

    def pair(tag, key, nd):
        return "%.*f\\pm%.*f" % (nd, A[tag][key][0], nd, A[tag][key][1])

    names = [
        # (macro, value)
        ("XStMidRone", pair("Mid", "r1", 2)),
        ("XStBroadRone", pair("Broad", "r1", 2)),
        ("XStNarrowRone", pair("Narrow", "r1", 2)),
        ("XStMidRoneMean", m("Mid", "r1", 2)),
        ("XStBroadRoneMean", m("Broad", "r1", 2)),
        ("XStNarrowRoneMean", m("Narrow", "r1", 2)),
        ("XStMidIn", m("Mid", "inband", 4)),
        ("XStBroadIn", m("Broad", "inband", 4)),
        ("XStNarrowIn", m("Narrow", "inband", 4)),
        ("XStMidPlat", m("Mid", "plateau", 3)),
        ("XStBroadPlat", m("Broad", "plateau", 3)),
        ("XStNarrowPlat", m("Narrow", "plateau", 3)),
        ("XStMidRatio", m("Mid", "ratio", 2)),
        ("XStBroadRatio", m("Broad", "ratio", 2)),
        ("XStNarrowRatio", m("Narrow", "ratio", 2)),
        ("XStRatioMin", "%.2f" % min(A[t]["ratio"] for t in A)),
        ("XStRatioMax", "%.2f" % max(A[t]["ratio"] for t in A)),
        ("XStMidFstar", m("Mid", "fstar", 2)),
        ("XStBroadFstar", m("Broad", "fstar", 2)),
        ("XStNarrowFstar", m("Narrow", "fstar", 2)),
        ("XStOnset", m("Mid", "onset", 2)),
        ("XStStep", "%.2f--%.2f" % tuple(A["Mid"]["step"])),
        ("XStMidEdge", m("Mid", "edge", 3)),
        ("XStBroadEdge", m("Broad", "edge", 3)),
        ("XStNarrowEdge", m("Narrow", "edge", 3)),
        ("XStBase", "%.3f" % out["baseline_plateau"]),
    ]
    lines = ["% Auto-generated by code/analyze_crossint.py -- do not edit."]
    for name, val in names:
        lines.append("%snewcommand{%s%s}{%s}" % (B, B, name, val))
    for sub in ("paper", "submission"):
        folder = os.path.join(ROOT, sub, "en" if sub == "paper" else "paper_en")
        open(os.path.join(folder, "gen_crossint.tex"), "w",
             encoding="utf-8", newline="").write("\n".join(lines) + "\n")

    # ---- main-text table -------------------------------------------------
    cap = ("Crossed spatial-statistics test at $v_{\\max}=0.25$: three "
           "training-medium families on the common test set, three paired "
           "seeds, no retraining. $\\varepsilon_{\\mathrm{in}}$ is the error over "
           "$f\\le4$; $r_{1}=\\varepsilon(5)/\\varepsilon(4)$; locators follow "
           "Section~\\ref{sec:stats}; plateau/trivial is the mean error over "
           "$f\\ge6$ divided by the paired trivial baseline, and the ratio is "
           "written as mean$\\pm$SD over seeds.")
    rows = []
    for tag, label in (("Broad", "0.06"), ("Mid", "0.12"), ("Narrow", "0.24")):
        a = A[tag]
        rows.append(
            "$%s$ & 3 & $%s$ & $%s$ & $%s$ & $%s$ & $%.2f$--$%.2f$ & $%s$ & $%s$ \\\\\n"
            % (label, pair(tag, "inband", 4), pair(tag, "r1", 2),
               m(tag, "fstar", 2), m(tag, "onset", 2),
               a["step"][0], a["step"][1],
               pair(tag, "plateau", 3),
               "%.3f\\pm%.3f" % (a["ratio"], a["ratio_sd"])))
    tab = (
        "\\begin{table*}\n\\centering\n\\caption{%s}\n"
        "\\label{tab:crossint}\n\\small\n\\setlength{\\tabcolsep}{3.6pt}\n"
        "\\begin{tabular}{lcccccccc}\n\\toprule\n"
        "$\\ell_c$ & seeds & $\\varepsilon_{\\mathrm{in}}$ & $r_{1}$ & "
        "$f^{\\star}$ & onset & largest-step interval & plateau & "
        "plateau/trivial \\\\\n"
        "\\midrule\n%s\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
        % (cap, "".join(rows)))
    for sub, folder in (("paper", "en"), ("submission", "paper_en")):
        open(os.path.join(ROOT, sub, folder, "gen_tab_crossint.tex"), "w",
             encoding="utf-8", newline="").write(tab)


def main():
    out = build()
    for tag, a in out["arms"].items():
        print("%-6s ell=%s  in=%.4f  r1=%.2f+-%.2f  plat=%.4f  ratio=%.2f  "
              "f*=%.2f onset=%.2f step=%.2f-%.2f  edge=%.4f"
              % (tag, a["ell"], a["inband"][0], a["r1"][0], a["r1"][1],
                 a["plateau"][0], a["ratio"], a["fstar"], a["onset"],
                 a["step"][0], a["step"][1], a["edge"][0]))
        assert a["fstar_seeds"].count(a["fstar"]) == len(SEEDS)
        assert a["onset_seeds"].count(a["onset"]) == len(SEEDS)
        assert all(tuple(s) == tuple(a["step"]) for s in a["step_seeds"])
    json.dump(out, open(os.path.join(RES, "crossint_verdict.json"), "w",
                        encoding="utf-8"), indent=1)
    emit_tex(out)
    print("wrote results/crossint_verdict.json, gen_crossint.tex, "
          "gen_tab_crossint.tex")


if __name__ == "__main__":
    main()
