# -*- coding: utf-8 -*-
"""Cross-contrast application of the depth-selected Born head (review check).

The main text states that a head calibrated at v_max=0.25 and applied at
v_max=1.00 without recalibrating gives errors of order 10^4.  That sentence
was carried over from an earlier draft and no current archive holds the
measurement.  This probe measures it on the paper's evaluation protocol.

Protocol (identical to code/ls_head_eval.py and code/anchor_baseline.py):
  - coefficients fitted by least squares on the first 512 in-band samples of
    the contrast's own training cache (train_a025), depth J = 8 (the depth
    selected on the in-band validation prefix for v_max=0.25);
  - the same coefficient vector is then applied at v_max=0.25 (own contrast)
    and at v_max=1.00 (mismatched contrast) without any refit;
  - n = 200 paired test media per frequency, seeds 60000+vi, all 15 F_TEST
    nodes, relative L2 of the total field ||psi_hat - psi|| / ||psi||.

CPU only.  Reads archived caches and solves reference fields for the test
media (no training).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import data as D
import evaluate as E
import physics as P
from train import load_cache

FIT_N = 512
ORDER = 8          # depth selected for v_max=0.25 (\DAMsel)
CAL_CACHE = "train_a025"
CAL_V = 0.25


class Zero(torch.nn.Module):
    def forward(self, x):
        return torch.zeros(x.shape[0], 2, x.shape[-2], x.shape[-1],
                           device=x.device, dtype=x.dtype)


def fit_head(dev="cpu"):
    d = load_cache(os.path.join(C.DATA, CAL_CACHE), dev)
    idx = torch.arange(FIT_N, device=dev)
    vf = d["v"][idx].float()
    kf, thf = d["k"][idx], d["th"][idx]
    pif = P.incident_plane_wave(vf.shape[-1], kf, thf, vf.device).to(torch.complex128)
    uf = d["psi"][idx].to(torch.complex128) - pif
    c, cond = D.fit_anchor_coeffs(vf, kf, thf, uf, ORDER)
    if c is None:
        raise SystemExit("fit refused, cond=%.3e" % cond)
    return c.float(), cond


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--freqs", default="all")
    ap.add_argument("--out", default=os.path.join(C.RES, "head_transfer_v161.json"))
    a = ap.parse_args()
    freqs = C.F_TEST if a.freqs == "all" else [float(x) for x in a.freqs.split(",")]
    ab, cond = fit_head()
    zero = Zero()
    out = dict(n=a.n, f_test=C.F_TEST, fit_n=FIT_N, order=ORDER,
               cal_cache=CAL_CACHE, cal_vmax=CAL_V, cond=cond,
               ab=[float(x) for x in ab], arms={})
    for vi, vmax in enumerate(C.VMAX_LIST):
        if vmax not in (0.25, 1.00):
            continue
        rows = []
        for f in freqs:
            t0 = time.time()
            e, _ = E.eval_cell(zero, f, vmax, n=a.n, device="cpu",
                               seed=60000 + vi, anchor="born", ab=ab,
                               order=ORDER, channels=None, emb="none")
            rows.append(dict(f=f, mean=float(np.mean(e)),
                             median=float(np.median(e)),
                             q90=float(np.quantile(e, 0.9))))
            print("v=%.2f f=%5.2f mean=%.4g  (%.1fs)" %
                  (vmax, f, rows[-1]["mean"], time.time() - t0), flush=True)
        sw = [r["mean"] for r in rows if r["f"] <= 4.0]
        pl = [r["mean"] for r in rows if r["f"] >= 6.0]
        out["arms"]["%.2f" % vmax] = dict(sweep=rows,
                                          in_band=float(np.mean(sw)) if sw else None,
                                          plateau=float(np.mean(pl)) if pl else None)
        print("v=%.2f  in=%.4g plateau=%.4g" %
              (vmax, out["arms"]["%.2f" % vmax]["in_band"] or -1,
               out["arms"]["%.2f" % vmax]["plateau"] or -1), flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
