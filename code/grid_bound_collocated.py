# -*- coding: utf-8 -*-
# Author: Longgang Wang
"""RMS-bound statistics recomputed on the collocated comparison.

Supersedes bound_cross.py, which restricted the 256^2 reference by a block mean
and therefore carried a half-cell translation inside delta.  This file builds
the reference, the model input and the target exactly as resubmit_stageb.py
does, so the eps quoted here is the same eps that Table (b) reports, and the
only quantity that differs from bound_cross.py is the restriction operator.
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import data as D
import physics as P
from evaluate import load_model

dev = "cuda" if torch.cuda.is_available() else "cpu"
SEED, VMAX = 61001, 0.25
FREQS = (4, 5)
CKPT = os.path.join(C.RUNS, "main_fno_a025_s0", "checkpoint.pt")
OUT = os.path.join(C.RES, "bound_cross_collocated.json")


def blockmean(x, fac=2):
    B = x.shape[0]
    N = x.shape[-1] // fac
    return x.reshape(B, N, fac, N, fac).mean(dim=(2, 4))


def flat(x):
    return x.reshape(x.shape[0], -1)


def run(n, device):
    g = torch.Generator(device=device).manual_seed(SEED)
    theta = torch.rand(n, generator=g, device=device) * 2 * np.pi
    gm = torch.Generator(device=device).manual_seed(SEED + 7777)
    v256 = P.make_contrast(256, n, 1.0, C.MM_REF, gm, device=device) * VMAX
    v128, v64 = blockmean(v256), blockmean(blockmean(v256))

    model, _ = load_model(CKPT, device)
    model.eval()

    rows = []
    for f in FREQS:
        fv = torch.full((n,), float(f), dtype=torch.float64, device=device)
        k = 2 * np.pi * fv
        psi64 = P.solve_ls(v64, k, theta, C.GAMMA, 64, tol=1e-9, maxiter=900,
                           device=device)
        psi256 = P.solve_ls(v256, k, theta, C.GAMMA, 256, tol=1e-9, maxiter=900,
                            device=device)
        with torch.no_grad():
            inc = P.incident_plane_wave(64, k, theta, device).to(torch.complex64)
            o = model(D.build_inputs(v64.float(), inc,
                                     torch.full((n,), float(f), device=device),
                                     emb="none"))
        pred = (inc + torch.complex(o[:, 0], o[:, 1])).to(torch.complex128)

        t64 = psi64
        t256 = psi256[:, ::4, ::4]

        a = flat(pred - t64)
        b = flat(t64 - t256)
        s = flat(t256)
        na, nb, ns = (torch.linalg.norm(x, dim=1) for x in (a, b, s))
        nab = torch.linalg.norm(a + b, dim=1)
        dot = (a.conj() * b).real.sum(dim=1)

        e64 = na / torch.linalg.norm(flat(t64), dim=1)
        e256 = nab / ns
        d = nb / ns
        e64p = na / ns
        bound_same = torch.sqrt(e64p ** 2 + d ** 2)
        bound_mixed = torch.sqrt(e64 ** 2 + d ** 2)
        cos = dot / (na * nb).clamp_min(1e-30)
        agg = torch.sqrt(e64.mean() ** 2 + d.mean() ** 2)

        rows.append(dict(
            f=f, n=n,
            e64=float(e64.mean()), e256=float(e256.mean()),
            delta=float(d.mean()),
            e64_same_denom=float(e64p.mean()),
            bound_same_denom=float(bound_same.mean()),
            bound_mixed_denom=float(bound_mixed.mean()),
            bound_aggregate=float(agg),
            ratio_aggregate=float(e256.mean() / agg),
            ratio_same=float((e256 / bound_same).mean()),
            ratio_max_same=float((e256 / bound_same).max()),
            cos_mean=float(cos.mean()), cos_sd=float(cos.std()),
            cos_negative_frac=float((cos < 0).float().mean()),
            viol_same=float((e256 > bound_same + 1e-12).float().mean()),
            exceed_max_same=float((e256 - bound_same).max()),
        ))
        print("[bound] f=%d  E=%.4f  eps=%.4f  delta=%.4f  bound=%.4f  "
              "ratio %.3f  viol %.0f%%  cos %+.3f"
              % (f, rows[-1]["e256"], rows[-1]["e64"], rows[-1]["delta"],
                 rows[-1]["bound_same_denom"], rows[-1]["ratio_same"],
                 100 * rows[-1]["viol_same"], rows[-1]["cos_mean"]), flush=True)
        del psi256
        if device == "cuda":
            torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    if not a.go:
        print("refusing to run without --go")
        return
    out = dict(n=a.n, seed=SEED, vmax=VMAX, gamma=C.GAMMA, corr=C.MM_REF,
               device=dev, rows=run(a.n, dev))
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote results/%s" % os.path.basename(OUT))


if __name__ == "__main__":
    main()
