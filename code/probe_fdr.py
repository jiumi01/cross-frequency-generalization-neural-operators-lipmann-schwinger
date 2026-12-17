# -*- coding: utf-8 -*-
"""Benjamini-Hochberg FDR control over the reported paired-test families.

Reviewer R3-M6 asked for family-wise or FDR control over the many comparisons.
This script collects the p-values actually reported in the manuscript from the
archived result files (never hard-coded), groups them into the families in
which they were presented, and applies Benjamini-Hochberg at q = 0.05 within
each family.  A family is defined by the comparison set quoted together in one
table/section, matching how a reader would multiplicity-adjust them.

Output: results/fdr_control.json  (all values recomputed, machine-checkable).
"""
import os
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
ALPHA = 0.05


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def walk_p(obj, path=""):
    out = {}
    if isinstance(obj, dict):
        if isinstance(obj.get("p"), (int, float)) and not isinstance(obj["p"], bool):
            out[path.strip("/")] = float(obj["p"])
        for k, v in obj.items():
            out.update(walk_p(v, path + "/" + str(k)))
    return out


def bh(pvals, alpha=ALPHA):
    """Return (qvalues, reject) using Benjamini-Hochberg step-up."""
    p = np.asarray(pvals, float)
    m = p.size
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / (np.arange(1, m + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.minimum(q, 1.0)
    q_out = np.empty(m, float)
    q_out[order] = q
    reject = q_out <= alpha
    return q_out, reject


def family(items):
    """items: list of (label, p).  Returns sorted-by-p BH table."""
    labels = [x[0] for x in items]
    pvals = [x[1] for x in items]
    q, rej = bh(pvals)
    rows = [dict(label=labels[i], p=float(pvals[i]),
                 q=float(q[i]), reject=bool(rej[i])) for i in range(len(items))]
    rows.sort(key=lambda r: r["p"])
    return dict(n=len(rows), alpha=ALPHA, rows=rows,
                n_reject=int(sum(rej)), n_lost=int(sum(r["q"] > ALPHA and r["p"] <= ALPHA for r in rows)))


def main():
    pc = load("p0_checks.json")
    paired = load("paired.json")
    bax = load("bax_read.json")
    cross = load("cross_cond.json")

    fam = {}

    # Family 1: architecture / ablation paired comparisons reported together.
    fam["architecture_paired"] = family(
        [(c["label"], c["p"]) for c in paired["cases"]])

    # Family 2: grid-part-a four checks (plateau, plateau>5, in-band, jump).
    gp = walk_p(pc.get("grid", {}).get("part_a", {}))
    fam["grid_part_a"] = family([(k, v) for k, v in gp.items()])

    # Family 3: Marmousi synthetic-vs-real windows at the two meshes.
    mm = {}
    for mesh in ("64", "128"):
        for k, v in walk_p(pc.get("marmousi", {}).get(mesh, {})).items():
            mm["%s/%s" % (mesh, k)] = v
    fam["marmousi_windows"] = family([(k, v) for k, v in mm.items()])

    # Family 4: surrogate vs real windows.
    sg = {}
    for mesh in ("64", "128"):
        for k, v in walk_p(pc.get("surrogate", {}).get(mesh, {})).items():
            sg["%s/%s" % (mesh, k)] = v
    fam["surrogate_windows"] = family([(k, v) for k, v in sg.items()])

    # Family 5: Born-basis head vs main, all reported comparisons.
    bp = {}
    for k, v in walk_p(bax.get("arms", {})).items():
        bp[k] = v
    fam["born_head"] = family([(k, v) for k, v in bp.items()])

    # Family 6: interaction term is a single pre-specified check.
    fam["frequency_interaction"] = family(
        [("cross_cond/interaction_p", float(cross["interaction_p"]))])

    out = dict(method="Benjamini-Hochberg step-up, q=0.05, within each reported family",
               alpha=ALPHA,
               source=["results/paired.json", "results/p0_checks.json",
                       "results/bax_read.json", "results/cross_cond.json"],
               families=fam)
    path = os.path.join(RES, "fdr_control.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("[fdr] wrote", path)
    for name, d in fam.items():
        lost = [r["label"] for r in d["rows"] if r["p"] <= ALPHA and r["q"] > ALPHA]
        print("  %-22s n=%2d reject=%2d lost=%d %s" %
              (name, d["n"], d["n_reject"], len(lost),
               ";".join(lost[:3])))


if __name__ == "__main__":
    main()
