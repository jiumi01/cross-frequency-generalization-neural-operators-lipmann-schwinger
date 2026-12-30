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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figures import (set_style, panel_label, despine, FULL_W,  # noqa: E402
                     BLUE, ORANGE, GREEN, VERMILION, FAINT, SKY, PINK)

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


set_style()
fig, axes = plt.subplots(1, 2, figsize=(FULL_W * 0.94, FULL_W * 0.44),
                         sharey=True,
                         gridspec_kw=dict(wspace=0.08))
for ax, v in zip(axes, (0.25, 1.00)):
    f = group(fft, v)
    p = group(pre, v)
    b = group(cbs, v)
    assert f and p and b

    # fftcost columns: f, Born(8), K4, K16, K32, K64, trained operator.  The
    # 4-pair column sits between Born and 16 pairs: reading [2,3,4] put K4 at
    # 16 pairs and K64 where the operator belongs, so the figure's "trained
    # operator" line was the 64-pair Krylov row.
    born = np.mean([c[1] for c in f])
    k = np.array([[c[3], c[4], c[5]] for c in f]).mean(0)
    fno = np.mean([c[6] for c in f])

    # precond columns: v, f, 4, 8, 16, 32 pairs
    pc = np.array([[c[1], c[2], c[3], c[4]] for c in p]).mean(0)

    # cbs columns: f, CBS, Krylov, trivial.  c[0] is the frequency: the dotted
    # "trivial" line was the 8-pair Krylov column and the Born-series marker
    # sat at the mean frequency (7.0) rather than at its own error.
    cb = np.mean([c[1] for c in b])
    triv = np.mean([c[3] for c in b])

    ax.loglog([4, 8, 16, 32], pc, "o-", color=BLUE, lw=1.3, ms=4.0,
              label="preconditioned Krylov")
    ax.loglog([16, 32, 64], k, "s--", color=ORANGE, lw=1.3, ms=4.0,
              label="unpreconditioned Krylov")
    ax.plot([8], [cb], "D", color=GREEN, ms=4.6,
            label="convergent Born (8 pairs)")
    ax.axhline(fno, color=VERMILION, lw=1.5, label="trained operator (4 pairs)")
    ax.axhline(triv, color=FAINT, lw=1.0, ls=":", label="trivial predictor")
    head = macro("DAPlatSel") if v < 0.5 else macro("HeadFullPlatStrong")
    comp = macro("BATwoPlat") if v < 0.5 else macro("BaxPlatStrong")
    ax.plot([8], [head], "v", color=SKY, ms=5.0, label="Born-basis head (8 pairs)")
    ax.plot([12], [comp], "P", color=PINK, ms=5.0,
            label="head + residual (12 pairs)")

    ax.text(0.03, 0.95, "truncated Born (8 pairs): %.3g (off scale)" % born,
            transform=ax.transAxes, fontsize=6.4, color="#6a3d9a", va="top")

    ax.set_xlim(2.6, 95)
    ax.set_ylim(5e-4, 30)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([4, 8, 16, 32, 64])
    ax.set_xticklabels(["4", "8", "16", "32", "64"])
    ax.set_xlabel("FFT pairs per evaluation")
    despine(ax)
    panel_label(ax, "ab"[0] if v < 0.5 else "b", r"$v_{\max}=%.2f$" % v)

axes[0].set_ylabel(r"mean relative $L_2$ error, $f=4$--$12$")
handles, labels = axes[0].get_legend_handles_labels()
# The legend sits ABOVE the panels: below them it printed through the two
# panel identifiers, which panel_label() sinks under the x-axis label.
fig.legend(handles, labels, fontsize=7.4, loc="upper center", ncol=4,
           frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.subplots_adjust(left=0.09, right=0.99, bottom=0.24, top=0.80, wspace=0.08)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.03)
fig.savefig(OUT[:-4] + ".png", dpi=400, bbox_inches="tight", pad_inches=0.03)
print("wrote", OUT)
print("v=0.25  precond", np.round(pc, 4), "krylov", np.round(k, 4),
      "fno", round(fno, 4), "cbs", round(cb, 4))
