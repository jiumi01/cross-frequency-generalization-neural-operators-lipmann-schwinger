# -*- coding: utf-8 -*-
"""Accuracy-versus-cost figure requested by reviewer 3, concern M4.

Every point is read back from the generated tables, never retyped:

  paper/en/gen_tab_fftcost.tex   truncated Born and unpreconditioned Krylov
  paper/en/gen_tab_precond.tex   frozen-mean preconditioned Bi-CGSTAB
  paper/en/gen_tab_cbs.tex       convergent Born series at eight FFT pairs

The tables are the output of make_results_tex.py, so a future regeneration of
the numbers regenerates this figure too.  Five frequencies are averaged within
each contrast; entries printed as ``$<0.001$`` are placed at the display floor.
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "paper", "en")
OUT = os.path.join(SRC, "figs", "fig_cost_accuracy.pdf")
FLOOR = 0.001


def macro(name):
    txt = open(os.path.join(SRC, "gen_macros.tex"), encoding="utf-8").read()
    m = re.search(r"\\newcommand\{\\" + name + r"\}\{([^}]+)\}", txt)
    assert m, "macro %s missing" % name
    return float(m.group(1))


def num(s):
    s = s.strip().strip("$").strip()
    s = s.replace("\\\\", "").replace("\\ ", "").strip()
    if s.startswith("<"):
        return FLOOR
    m = re.fullmatch(r"([0-9.]+)\\times10\^\{?(-?\d+)\}?", s)
    if m:
        return float(m.group(1)) * 10.0 ** int(m.group(2))
    return float(s)


def rows(path, inline=False):
    out = []
    contrast = None
    for line in open(path, encoding="utf-8"):
        m = re.search(r"v_\{\\max\}=([0-9.]+)", line)
        if m:
            contrast = float(m.group(1))
            continue
        if not line.strip().startswith("&") and re.match(r"\s*\$?[0-9]+\.[0-9]+\$?\s*&", line):
            cells = [num(c) for c in line.split("&") if c.strip()]
            if inline:
                contrast = cells[0]
                cells = cells[1:]
            out.append((contrast, cells))
    return out


fft = rows(os.path.join(SRC, "gen_tab_fftcost.tex"))
pre = rows(os.path.join(SRC, "gen_tab_precond.tex"), inline=True)
cbs = rows(os.path.join(SRC, "gen_tab_cbs.tex"), inline=True)
assert fft and pre and cbs, "generated cost tables not found"


def group(data, v):
    return [c for vv, c in data if abs(vv - v) < 1e-9]


fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.4), sharey=True)
for ax, v in zip(axes, (0.25, 1.00)):
    f = group(fft, v)
    p = group(pre, v)
    b = group(cbs, v)
    assert f and p and b

    # fftcost columns: f, Born(8), K16, K32, K64, FNO
    born = np.mean([c[1] for c in f])
    k = np.array([[c[2], c[3], c[4]] for c in f]).mean(0)
    fno = np.mean([c[5] for c in f])

    # precond columns: v, f, 4, 8, 16, 32 pairs
    pc = np.array([[c[1], c[2], c[3], c[4]] for c in p]).mean(0)

    # cbs columns: v, f, CBS, Krylov, trivial
    cb = np.mean([c[0] for c in b])
    triv = np.mean([c[2] for c in b])

    ax.loglog([4, 8, 16, 32], pc, "o-", color="#1f77b4", label="preconditioned Krylov")
    ax.loglog([16, 32, 64], k, "s--", color="#ff7f0e", label="unpreconditioned Krylov")
    ax.plot([8], [cb], "D", color="#2ca02c", label="convergent Born (8 pairs)")
    ax.axhline(fno, color="#d62728", lw=1.6, label="trained operator (4 pairs)")
    ax.axhline(triv, color="0.45", lw=1.0, ls=":", label="trivial predictor")
    head = macro("DAPlatSel") if v < 0.5 else macro("HeadFullPlatStrong")
    comp = macro("BATwoPlat") if v < 0.5 else macro("BaxPlatStrong")
    ax.plot([8], [head], "v", color="#17becf", label="Born-basis head (8 pairs)")
    ax.plot([12], [comp], "P", color="#bcbd22", ms=5,
            label="head + residual (12 pairs)")

    ax.text(0.03, 0.94, "truncated Born (8 pairs): %.3g (off scale)" % born,
            transform=ax.transAxes, fontsize=6, color="#6a3d9a", va="top")

    ax.set_xlim(2.5, 90)
    ax.set_ylim(5e-4, 20)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([4, 8, 16, 32, 64])
    ax.set_xticklabels(["4", "8", "16", "32", "64"])
    ax.set_xlabel("FFT pairs per evaluation")
    ax.set_title("$v_{\\max}=%.2f$" % v, fontsize=9)
    ax.grid(True, which="both", lw=0.25, alpha=0.5)
    ax.tick_params(labelsize=7)

axes[0].set_ylabel("mean relative $L_2$ over $f=4,5,6,8,12$")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, fontsize=6, loc="lower center", ncol=4,
           frameon=False, bbox_to_anchor=(0.5, 0.005))
fig.suptitle("Accuracy at equal FFT budget (200 paired media)", fontsize=9)
fig.subplots_adjust(left=0.10, right=0.99, bottom=0.28, top=0.82, wspace=0.08)
fig.savefig(OUT, bbox_inches="tight")
print("wrote", OUT)
print("v=0.25  precond", np.round(pc, 4), "krylov", np.round(k, 4),
      "fno", round(fno, 4), "cbs", round(cb, 4))
