"""Re-score the head-alone rows of the head-consistency table.

Why this exists
---------------
`results/ls_head_alone.json` was produced before `evaluate.build` stopped
truncating the term list it returns, so its "truncated" and "full" rows differ
by which list `anchored_u` received -- a distinction the current code cannot
express.  Re-running that script today therefore cannot reproduce the printed
numbers (0.393 at v=0.50 recomputes to 0.263), and a table cell that no current
code path can regenerate is exactly what the rest of this project refuses to
print.

This script re-derives the same two predictors from one coefficient vector and
one basis, under the manuscript metric:

    head_full   : sum all M fitted terms      (what the corrected arms ship)
    head_trunc  : sum the first K of the same M-term fit  (the defect)

Both are scored as ||u_hat - u||_2 / ||psi||_2 on n=200 media, seeds
60000+vi per frequency -- the same draw and the same normalisation as the
trained arms' evaluation records, so the numbers are directly comparable with
the corrected-arm column of the table.

CPU only.  Nothing here trains.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import data as D
import evaluate as E

DEV = "cpu"
DT = torch.complex128
N = 200
ARMS = {0.50: ("a050", "train_a050", 8, 4),
        1.00: ("a100", "train_a100", 7, 2)}
FIT_N = 512


class Zero(torch.nn.Module):
    def forward(self, x):
        return torch.zeros(x.shape[0], 2, x.shape[-2], x.shape[-1],
                           device=x.device, dtype=x.dtype)


def coeffs(cache, order):
    """The coefficients exactly as train.py seeds them (first 512 samples)."""
    import train
    d = train.load_cache(os.path.join(C.DATA, cache), DEV)
    idx = torch.arange(FIT_N, device=DEV)
    with torch.no_grad():
        vf = d["v"][idx].float()
        c, cond = D.fit_anchor_coeffs(vf, d["k"][idx], d["th"][idx],
                                      (d["psi"][idx].to(DT)
                                       - E.P.incident_plane_wave(
                                           vf.shape[-1], d["k"][idx],
                                           d["th"][idx], DEV).to(DT)),
                                      order)
    if c is None:
        raise SystemExit("LS fit refused (cond=%.2e) on %s" % (cond, cache))
    return c.float(), float(cond)


def main():
    zero = Zero()
    out = dict(n=N, f_test=list(C.F_TEST),
               metric="relative L2 of the total field, ||u_hat-u||_2/||psi||_2",
               note="one coefficient vector per arm; the two rows differ only "
                    "in how many of its terms are summed",
               arms={})
    for vi, vmax in enumerate(C.VMAX_LIST):
        if vmax not in ARMS:
            continue
        tag, cache, M, K = ARMS[vmax]
        ab, cond = coeffs(cache, M)
        rows = {"full": [], "truncated": []}
        for f in C.F_TEST:
            d = D.sample_batch(N, 60000 + vi, DEV, vmax_lo=vmax,
                               vmax_hi=vmax, f_fixed=f)
            x, inc, born = E.build(C.N, d["k"], d["theta"], d["v"], DEV,
                                   emb="none", anchor="born", order=M,
                                   channels=K)
            psi = d["psi"].to(DT)
            u = psi - inc.to(DT)
            uhat = torch.zeros_like(u)
            for name, terms in (("full", born), ("truncated", born[:K])):
                pred = D.anchored_u(uhat, terms, ab.to(DEV)).to(DT)
                num = torch.linalg.norm((pred - u).reshape(N, -1), dim=1)
                den = torch.linalg.norm(psi.reshape(N, -1), dim=1).clamp_min(1e-12)
                e = (num / den).cpu().numpy()
                rows[name].append(dict(f=float(f), mean=float(e.mean()),
                                       median=float(np.median(e))))
        rec = dict(order=M, channels=K, cond=cond,
                   ab=[float(z) for z in ab])
        for name, rr in rows.items():
            rec[name] = dict(
                in_band=float(np.mean([r["mean"] for r in rr if r["f"] <= 4.0])),
                plateau=float(np.mean([r["mean"] for r in rr if r["f"] >= 6.0])),
                sweep=rr)
        out["arms"]["%.2f" % vmax] = rec
        print("v=%.2f  M=%d K=%d  full in %.4f plat %.4f | trunc in %.4f "
              "plat %.4f" % (vmax, M, K, rec["full"]["in_band"],
                             rec["full"]["plateau"],
                             rec["truncated"]["in_band"],
                             rec["truncated"]["plateau"]), flush=True)
    p = os.path.join(C.RES, "head_rescore.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()
