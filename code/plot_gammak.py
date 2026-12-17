# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""Render the converged fixed-gamma*k control and its supplementary table."""
import os
import sys
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import common as C
sys.path.insert(0, r"C:\Users\up\AppData\Local\Doubao\User Data\Default\.doubao\agent_mode\workspace\.user_skills\matplotlib\scripts")
from ieee_style import apply_ieee_style, fig_ax, save_fig, panel_label


def main():
    d = json.load(open(os.path.join(C.RES, "resubmit_gammak_full.json"),
                       encoding="utf-8"))
    rows = sorted(d["rows"], key=lambda r: r["f"])
    assert len(rows) == len(C.F_TEST) and d["n"] == 200
    assert max(r["res_fixed_max"] for r in rows) <= 1e-9
    f = np.array([r["f"] for r in rows])
    mm = np.array([r["model_main_mean"] for r in rows])
    mf = np.array([r["model_fixed_mean"] for r in rows])
    tm = np.array([r["trivial_main_mean"] for r in rows])
    tf = np.array([r["trivial_fixed_mean"] for r in rows])
    idx = {float(x): i for i, x in enumerate(f)}
    summary = dict(
        n=d["n"], frequencies=len(rows),
        max_main_residual=max(r["res_main_max"] for r in rows),
        max_fixed_residual=max(r["res_fixed_max"] for r in rows),
        main_r1=float(mm[idx[5.0]] / mm[idx[4.0]]),
        fixed_r1=float(mf[idx[5.0]] / mf[idx[4.0]]),
        main_edge_ratio=float(mm[idx[4.25]] / mm[idx[4.0]]),
        fixed_edge_ratio=float(mf[idx[4.25]] / mf[idx[4.0]]),
        main_plateau=float(mm[f >= 6].mean()),
        fixed_plateau=float(mf[f >= 6].mean()),
        main_trivial_plateau=float(tm[f >= 6].mean()),
        fixed_trivial_plateau=float(tf[f >= 6].mean()),
        fixed_plateau_over_trivial=float(mf[f >= 6].mean() / tf[f >= 6].mean()))
    C.save_json(summary, os.path.join(C.RES, "resubmit_gammak_summary.json"))

    apply_ieee_style(lang="en", columns=2, base_font=8)
    fig, axes = fig_ax("double", height=2.45, ncols=2)
    for ax, a, b, title in (
            (axes[0], mm, mf, "Trained FNO"),
            (axes[1], tm, tf, "Trivial baseline")):
        ax.axvspan(1, 4, color="#E5E5E5", zorder=0)
        ax.plot(f, a, "o-", color="#0072B2", ms=3,
                label=r"Main: $\gamma=0.05$")
        ax.plot(f, b, "s--", color="#D55E00", ms=3,
                label=r"Control: $\gamma k$ fixed")
        ax.axvline(4, color="0.35", lw=0.7, ls=":")
        ax.set_yscale("log")
        ax.set_xlim(1.2, 12.2)
        ax.set_ylim(0.03, 2.2)
        ax.set_xticks([2, 4, 6, 8, 10, 12])
        ax.set_xlabel(r"Frequency $f$ (wavelengths per domain)")
        ax.set_ylabel(r"Relative $L_2$ error")
        ax.set_title(title, pad=3)
        ax.legend(loc="lower right")
    panel_label(axes[0], "(a)")
    panel_label(axes[1], "(b)")
    save_fig(fig, os.path.join(ROOT, "paper", "en", "fig_gammak"),
             formats=("pdf", "png"))

    lines = [r"\begin{tabular}{rrrrrr}", r"\toprule",
             r"$f$ & \multicolumn{2}{c}{FNO error} & \multicolumn{2}{c}{Trivial error} & max residual \\",
             r" & main & fixed $\gamma k$ & main & fixed $\gamma k$ & fixed $\gamma k$ \\",
             r"\midrule"]
    for r in rows:
        lines.append("%.2f & %.4f & %.4f & %.4f & %.4f & %.2e \\\\" %
                     (r["f"], r["model_main_mean"], r["model_fixed_mean"],
                      r["trivial_main_mean"], r["trivial_fixed_mean"],
                      r["res_fixed_max"]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(ROOT, "paper", "en", "gen_tab_gammak.tex"), "w",
              encoding="utf-8") as h:
        h.write("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
