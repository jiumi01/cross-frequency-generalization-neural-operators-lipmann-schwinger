"""Compute the four mechanism-arm locators from archived evaluation files.

All numbers printed here are meant to be emitted as macros by
make_results_tex.py; this script is the independent check that the numbers
quoted in the response letter match the archive.
"""
import json, os, glob
import numpy as np

RES = "results"
ARMS = {
    "baseline": "main_fno_a025_",
    "nof": "nof_fno_a025_",
    "nonorm": "nonorm_fno_a025_",
    "tune300": "tune300_a025_",
    "film": "film_a025_",
}

def load(prefix):
    names = sorted(os.path.basename(p)[5:-5] for p in glob.glob(os.path.join(RES, "eval_%s*.json" % prefix)))
    names = [n for n in names if n.startswith(prefix) and not any(m in n for m in ("_128", "_g64", "_g128", "_g256", "_cl0", "_cl1", "_cl2"))]
    ev = [json.load(open(os.path.join(RES, "eval_%s.json" % n), encoding="utf-8")) for n in names]
    return names, ev

def stats(ev, vmax=0.25):
    key = "%.2f" % vmax
    fs = np.asarray(ev[0]["f_test"], float)
    curves = []
    for d in ev:
        rows = {r["f"]: r["mean"] for r in d["sweep"][key]}
        curves.append([rows.get(f, np.nan) for f in fs])
    M = np.nanmean(np.asarray(curves), axis=0)
    e4 = M[np.isclose(fs, 4.0)][0] if np.isclose(fs, 4.0).any() else np.nan
    e5 = M[np.isclose(fs, 4.25)][0] if np.isclose(fs, 4.25).any() else np.nan
    plate = float(np.mean(M[fs >= 6]))
    ib = np.asarray([np.mean([r["mean"] for r in d["sweep"][key] if r["f"] <= 4.0]) for d in ev])
    fstar = next((f for f, e in zip(fs, M) if np.isfinite(e) and np.isfinite(e4) and e > 6*e4), float("nan"))
    onset = next((f for f, e in zip(fs, M) if np.isfinite(e) and e >= 0.5*plate), float("nan"))
    dif = np.diff(M)
    i = int(np.nanargmax(dif))
    return dict(n=len(ev), inband=float(np.mean(ib)), e4=float(e4), e5=float(e5),
                ratio=float(e5/e4), plate=plate, fstar=float(fstar), onset=float(onset),
                step=(float(fs[i]), float(fs[i+1])), step_d=float(dif[i]))

if __name__ == "__main__":
    for tag, pref in ARMS.items():
        names, ev = load(pref)
        if not ev:
            print(tag, "NO DATA"); continue
        s = stats(ev)
        print("%-9s n=%d  in=%.4f e4=%.4f e5=%.4f r=%.2f plate=%.4f f*=%.2f onset=%.2f step=%.2f->%.2f (%.3f)" %
              (tag, s["n"], s["inband"], s["e4"], s["e5"], s["ratio"], s["plate"],
               s["fstar"], s["onset"], s["step"][0], s["step"][1], s["step_d"]))
        print("   ", names)
