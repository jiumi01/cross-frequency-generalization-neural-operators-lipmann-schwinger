# Author: Longgang Wang
"""Resubmission diagnostic: does the reference-convergence study measure
discretization error, a half-cell registration offset, or incident-field
aliasing?

Reviewer 1 (comment 2) and Reviewer 3 (M1) observe that the reported
differences between grids are first order in h, proportional to f, and that
their magnitudes coincide with k h / 2 for h = 1/128 (0.098 at f = 4,
0.294 at f = 12).  That is the signature of comparing a block-mean
downsampled field, whose effective sample sits at the *cell centre*
x = j/128 + h/2, against a collocation solve whose sample sits at the *node*
x = j/128.

Three factors are separated here:

  medium restriction
     block   v128 = blockmean(v256), v64 = blockmean(v128)   [as submitted]
     point   v128 = v256[::2, ::2],  v64 = v256[::4, ::4]    [collocated]

  field comparison
     block   rel_l2(blockmean(psi_fine), psi_coarse)          [as submitted]
     stride  rel_l2(psi_fine[::s, ::s], psi_coarse)           [collocated nodes]
     spec    rel_l2(spec_restrict(psi_fine, Nc), psi_coarse)  [modal restriction]

  incidence
     generic  theta ~ U[0, 2pi)   [as submitted: the plane wave is not a grid
                                   mode, so it is discontinuous across the
                                   periodic seam and its aliasing differs per
                                   grid]
     axial    theta = 0, integer f [the wave IS a grid mode at every
                                   resolution, so the seam carries nothing]

For every combination the total field psi and the scattered field
u = psi - psi_inc are scored separately, and the observed order
p = log2(d(64,128) / d(128,256)) is reported.

The "block|block|psi|generic" cell must reproduce results/grid_conv_three.json.

Run:  python code/resubmit_gridcheck.py --go [--n 32] [--axial]
Out:  results/resubmit_gridcheck.json  /  resubmit_gridcheck_axial.json
"""
import os
import sys
import time
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import physics as P

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FREQS_AXIAL = [4, 5, 6, 8, 10, 12]


def blockmean(x, f=2):
    B = x.shape[0]
    N = x.shape[-1] // f
    return x.reshape(B, N, f, N, f).mean(dim=(2, 4))


def stride(x, f=2):
    return x[:, ::f, ::f]


def spec_restrict(x, Nc):
    """Resample an N x N field on Nc nodes keeping only the Nc x Nc lowest modes."""
    N = x.shape[-1]
    F = torch.fft.fft2(x)
    mf = torch.fft.fftfreq(Nc, d=1.0 / Nc, device=x.device).round().long()  # -Nc/2..Nc/2-1
    mN = torch.fft.fftfreq(N, d=1.0 / N, device=x.device).round().long()
    idx = []
    for m in mf.tolist():
        idx.append(int(np.where(mN.cpu().numpy() == m)[0][0]))
    idx = torch.tensor(idx, device=x.device)
    sub = F.index_select(-2, idx).index_select(-1, idx)
    # torch.fft.ifft2 normalises by Nc**2, the coefficients came from an
    # unnormalised N**2 transform, so the nodal values on the coarse grid are
    # (Nc/N)**2 * ifft2(sub).  Without the factor the operator returned 16x the
    # field at 256->64 and every difference read 3.0.
    return torch.fft.ifft2(sub) * (float(Nc) / float(N)) ** 2


def rel_l2(pred, target):
    num = torch.linalg.norm((pred - target).reshape(pred.shape[0], -1), dim=1)
    den = torch.linalg.norm(target.reshape(target.shape[0], -1), dim=1).clamp_min(1e-12)
    return num / den


def make_media(n, seed, vmax, n_grid, device):
    g = torch.Generator(device=device).manual_seed(int(seed) + 7777)
    return P.make_contrast(n_grid, n, 1.0, C.MM_REF, g, device) * vmax


def solve_at(v, f, theta, n_grid, device):
    nb = v.shape[0]
    fv = torch.full((nb,), float(f), dtype=torch.float64, device=device)
    return P.solve_ls(v, 2 * np.pi * fv, theta, C.GAMMA, n_grid,
                      tol=1e-9, maxiter=900, device=device)


def order(d_fine, d_coarse):
    return float(np.log2(max(d_fine, 1e-14) / max(d_coarse, 1e-14)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=61001)
    ap.add_argument("--vmax", type=float, default=0.25)
    ap.add_argument("--axial", action="store_true")
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    if not a.go:
        print("refusing to run without --go")
        return

    dev, n, seed, vmax = DEV, a.n, a.seed, a.vmax
    g = torch.Generator(device=dev).manual_seed(seed)
    if a.axial:
        theta = torch.zeros(n, dtype=torch.float64, device=dev)
    else:
        theta = torch.rand(n, generator=g, device=dev) * 2 * np.pi

    v256 = make_media(n, seed, vmax, 256, dev)
    fam = {"block": {"256": v256, "128": blockmean(v256),
                     "64": blockmean(blockmean(v256))},
           "point": {"256": v256, "128": v256[:, ::2, ::2],
                     "64": v256[:, ::4, ::4]}}

    tag = "axial" if a.axial else "generic"
    out = {"mode": tag, "freqs": FREQS_AXIAL, "gamma": C.GAMMA, "corr": C.MM_REF,
           "n": n, "seed": seed, "vmax": vmax, "rows": []}
    t0 = time.time()

    for f in FREQS_AXIAL:
        psi, inc = {}, {}
        for fam_name, grids in fam.items():
            for gtag, v in grids.items():
                N = int(gtag)
                psi[(fam_name, gtag)] = solve_at(v, f, theta, N, dev)
                kv = 2 * np.pi * torch.full((n,), float(f), dtype=torch.float64, device=dev)
                inc[(fam_name, gtag)] = P.incident_plane_wave(N, kv, theta, dev)

        row = {"f": f, "kh_over_2": float(2 * np.pi * f / 256.0), "cells": {}}
        for fam_name in ("block", "point"):
            for op in ("block", "stride", "spec"):
                def prep(store, fine_tag, coarse_tag, fac=2):
                    pf = store[(fam_name, fine_tag)]
                    pc = store[(fam_name, coarse_tag)]
                    if op == "block":
                        return blockmean(pf, fac), pc
                    if op == "stride":
                        return stride(pf, fac), pc
                    return spec_restrict(pf, int(coarse_tag)), pc

                for field in ("psi", "u"):
                    if field == "psi":
                        a1, b1 = prep(psi, "256", "128")
                        a0, b0 = prep(psi, "128", "64")
                    else:
                        f1, c1 = prep(psi, "256", "128")
                        fi1, ci1 = prep(inc, "256", "128")
                        a1, b1 = f1 - fi1, c1 - ci1
                        f0, c0 = prep(psi, "128", "64")
                        fi0, ci0 = prep(inc, "128", "64")
                        a0, b0 = f0 - fi0, c0 - ci0
                    # Denominator convention: grid_conv_three.py normalises by
                    # the REFINED field, rel_l2(psi_coarse, restrict(psi_fine)),
                    # and the submitted Table was built that way.  Keep it so the
                    # block column reproduces the published numbers exactly and
                    # only the restriction operator changes between columns.
                    d1 = rel_l2(b1, a1).mean().item()
                    d0 = rel_l2(b0, a0).mean().item()
                    g1, e1 = prep(psi, "256", "64", 4)
                    if field == "u":
                        gi1, ei1 = prep(inc, "256", "64", 4)
                        g1, e1 = g1 - gi1, e1 - ei1
                    d2 = rel_l2(e1, g1).mean().item()
                    row["cells"]["%s|%s|%s" % (fam_name, op, field)] = {
                        "d64v128": d0, "d128v256": d1, "d64v256": d2,
                        "p": order(d0, d1)}

        out["rows"].append(row)
        print("[%s f=%2d] kh/2=%.3f" % (tag, f, row["kh_over_2"]), flush=True)
        for k, v in row["cells"].items():
            print("     %-22s d64v128=%.5f  d128v256=%.5f  d64v256=%.5f  p=%.2f"
                  % (k, v["d64v128"], v["d128v256"], v["d64v256"], v["p"]),
                  flush=True)
        del psi, inc
        if dev == "cuda":
            torch.cuda.empty_cache()

    out["total_s"] = time.time() - t0
    name = "resubmit_gridcheck_%s.json" % tag
    C.save_json(out, os.path.join(C.RES, name))
    print("saved results/%s  %.0fs" % (name, time.time() - t0))


if __name__ == "__main__":
    main()

