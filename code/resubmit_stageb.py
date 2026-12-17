# -*- coding: utf-8 -*-
# Author: Longgang Wang
"""Stage B, redone at collocated nodes.

Why this file exists
--------------------
The submitted convergence study restricted a fine-grid field onto the coarse
grid with a BLOCK MEAN.  A cell average is registered at the cell centre,
x = (j + 1/2) h, while the collocation solve of (eq:discrete) stores the nodal
value at x = j h.  Comparing the two therefore mixes the discretisation error
of the operator with a rigid half-cell translation of size h/2.

This file repeats stage B with the restriction that keeps the sampling points
identical (stride), so that the coarse and the fine grid are compared at the
same nodes, and keeps the block-mean number alongside it so that the size of
the artefact can be reported rather than argued.

Reported per frequency and per contrast:
    e64, e128, e256   trained FNO scored against the 64/128/256 reference,
                      restricted to the 64-grid nodes (stride) or cell-averaged
                      (block), the latter for comparison only
    b64, b128, b256   the trivial phi_inc predictor scored identically
    plateau and ratio plateau / baseline, under each restriction
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import physics as P
import data as D
from evaluate import load_model

dev = "cuda" if torch.cuda.is_available() else "cpu"
FREQS = [4, 5, 6, 8, 10, 12]
OUT = "resubmit_stageb.json"


def blockmean(x, f=2):
    B = x.shape[0]
    N = x.shape[-1] // f
    return x.reshape(B, N, f, N, f).mean(dim=(2, 4))


def stride(x, f=2):
    """Keep every f-th node.  Node j of the coarse grid is node f*j of the fine
    grid, i.e. both sit at x = j h_c, so the sampling points coincide."""
    return x[:, ::f, ::f]


def restrict(x, factor, op):
    return stride(x, factor) if op == "stride" else blockmean(x, factor)


def rel_l2(pred, target):
    num = torch.linalg.norm((pred - target).reshape(pred.shape[0], -1), dim=1)
    den = torch.linalg.norm(target.reshape(target.shape[0], -1), dim=1).clamp_min(1e-12)
    return num / den


def make_media(n, seed, vmax, n_grid, device):
    g = torch.Generator(device=device).manual_seed(int(seed) + 7777)
    return P.make_contrast(n_grid, n, 1.0, C.MM_REF, g, device) * vmax


def solve_at(v, f, theta, n_grid, device):
    n_b = v.shape[0]
    fv = torch.full((n_b,), float(f), dtype=torch.float64, device=device)
    k = 2 * np.pi * fv
    return P.solve_ls(v, k, theta, C.GAMMA, n_grid, tol=1e-9, maxiter=900,
                      device=device)


def run(n, seed, vmax, device, ckpt):
    g = torch.Generator(device=device).manual_seed(seed)
    theta = torch.rand(n, generator=g, device=device) * 2 * np.pi
    v256 = make_media(n, seed, vmax, 256, device)
    v128 = blockmean(v256)
    v64 = blockmean(v128)

    model, ck = load_model(ckpt, device)
    model.eval()
    state = {"f": 0.0}

    @torch.no_grad()
    def predict(v_in):
        kv = 2 * np.pi * torch.full((n,), float(state["f"]), dtype=torch.float64,
                                    device=device)
        inc = P.incident_plane_wave(64, kv, theta, device).to(torch.complex64)
        fv = torch.full((n,), float(state["f"]), device=device)
        o = model(D.build_inputs(v_in.float(), inc, fv, emb="none"))
        u = torch.complex(o[:, 0], o[:, 1])
        return (inc + u).to(torch.complex128), inc.to(torch.complex128)

    rows = []
    t0 = time.time()
    for f in FREQS:
        state["f"] = float(f)
        kv = 2 * np.pi * torch.full((n,), float(f), dtype=torch.float64, device=device)
        inc64 = P.incident_plane_wave(64, kv, theta, device)

        psi256 = solve_at(v256, f, theta, 256, device)
        psi128 = solve_at(v128, f, theta, 128, device)
        psi64 = solve_at(v64, f, theta, 64, device)
        pred, _ = predict(v64)

        row = {"f": f}
        for op in ("stride", "block"):
            t64 = psi64
            t128 = restrict(psi128, 2, op)
            t256 = restrict(psi256, 4, op)
            predx = pred if op == "stride" else pred  # prediction lives on 64 nodes
            row[op] = dict(
                e64=rel_l2(predx, t64).mean().item(),
                e128=rel_l2(predx, t128).mean().item(),
                e256=rel_l2(predx, t256).mean().item(),
                b64=rel_l2(inc64, t64).mean().item(),
                b128=rel_l2(inc64, t128).mean().item(),
                b256=rel_l2(inc64, t256).mean().item())

        # per-sample bound test on the collocated path: is the increment from
        # the 64 reference to the 256 reference bounded by sqrt(e^2 + delta^2)?
        t256s = restrict(psi256, 4, "stride")
        ep = rel_l2(pred, psi64)
        em = rel_l2(pred, t256s)
        dm = rel_l2(t256s, psi64)
        bound = torch.sqrt(ep ** 2 + dm ** 2)
        dp = (pred - psi64).reshape(n, -1)
        dq = (t256s - psi64).reshape(n, -1)
        nrm = (torch.linalg.norm(dp, dim=1)
               * torch.linalg.norm(dq, dim=1)).clamp_min(1e-30)
        row["bound"] = dict(
            viol=float((em > bound).float().mean().item()),
            cos_mean=float(((dp.conj() * dq).real.sum(1) / nrm).mean().item()),
            delta_mean=float(dm.mean().item()))

        # input-path control: the model sees a medium drawn natively at 64^2
        # instead of one downsampled from 256^2, scored against its own 64^2
        # reference.  Restriction-independent, so it carries over unchanged.
        v64nat = make_media(n, seed, vmax, 64, device)
        psinat = solve_at(v64nat, f, theta, 64, device)
        prednat, _ = predict(v64nat)
        row["e_native"] = rel_l2(prednat, psinat).mean().item()

        rows.append(row)
        print("[B] vmax=%-5s f=%-4g | stride eps=%.4f/%.4f/%.4f  "
              "block eps=%.4f/%.4f/%.4f  triv=%.3f  viol=%.0f%%  (%.0fs)"
              % (vmax, f, row["stride"]["e64"], row["stride"]["e128"],
                 row["stride"]["e256"], row["block"]["e64"], row["block"]["e128"],
                 row["block"]["e256"], row["stride"]["b64"],
                 100 * row["bound"]["viol"], time.time() - t0), flush=True)
        del psi256
        if device == "cuda":
            torch.cuda.empty_cache()
    return rows


def summarize(rows, key):
    """Plateau and plateau-to-baseline ratio, both averaged over f >= 6.

    The averaging window matches _plat_mean in make_results_tex.py, which is
    where the submitted GridPlatShift and GridRatioShift were defined, so the
    replacement numbers are the same functional of the same rows.
    """
    sub = [r for r in rows if r["f"] >= 6.0]
    p64 = np.mean([r[key]["e64"] for r in sub])
    p256 = np.mean([r[key]["e256"] for r in sub])
    t64 = np.mean([r[key]["b64"] for r in sub])
    t256 = np.mean([r[key]["b256"] for r in sub])
    return dict(plate_pct=100 * (p256 / p64 - 1.0),
                ratio_pct=100 * ((p256 / t256) / (p64 / t64) - 1.0),
                p64=float(p64), p256=float(p256))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-soft", type=int, default=64)
    ap.add_argument("--n-strong", type=int, default=32)
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    if not a.go:
        print("refusing to run without --go")
        return

    ck = {"0.25": os.path.join(C.RUNS, "main_fno_a025_s0", "checkpoint.pt"),
          "1.00": os.path.join(C.RUNS, "main_fno_a100_s0", "checkpoint.pt")}
    out = dict(stage="stageB-collocated", freqs=FREQS, gamma=C.GAMMA,
               corr=C.MM_REF, device=dev)
    t0 = time.time()
    for tag, vmax, n, seed in (("0.25", 0.25, a.n_soft, 61001),
                               ("1.00", 1.00, a.n_strong, 61002)):
        rows = run(n, seed, vmax, dev, ck[tag])
        out[tag] = dict(vmax=vmax, n=n, seed=seed, rows=rows,
                        sum_stride=summarize(rows, "stride"),
                        sum_block=summarize(rows, "block"))
        print("[sum] vmax=%s  stride plateau=%.1f%% ratio=%.1f%%   "
              "block plateau=%.1f%% ratio=%.1f%%"
              % (tag, out[tag]["sum_stride"]["plate_pct"],
                 out[tag]["sum_stride"]["ratio_pct"],
                 out[tag]["sum_block"]["plate_pct"],
                 out[tag]["sum_block"]["ratio_pct"]), flush=True)

    out["total_s"] = time.time() - t0
    C.save_json(out, os.path.join(C.RES, OUT))
    print("saved results/%s  %.0fs" % (OUT, time.time() - t0))


if __name__ == "__main__":
    main()
