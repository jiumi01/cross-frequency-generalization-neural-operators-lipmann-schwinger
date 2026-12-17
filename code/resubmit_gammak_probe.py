# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""Feasibility probe for the "hold gamma*k constant" control (Reviewer 3, Q4).

Reviewer 3 asks how much of the plateau the eightfold shrinkage of the
attenuation length in domain units explains, and proposes a control that holds
gamma*k constant, i.e. gamma(f) = gamma_0 f_0 / f.  That control was attempted
and is reported here rather than silently dropped, because the reason it cannot
be run is itself a measurement:

  holding gamma*k fixed while holding the grid, the contrast and the tolerance
  fixed drives gamma to 0.0042 at f = 12.  The discrete operator is then
  near-singular on the resonant circle, and Bi-CGSTAB does not converge in any
  iteration budget that is affordable for a 200-media sweep: 40 iterations leave
  a relative residual of 8.6e-3, against 9.1e-10 for the main protocol at the
  same f.  A "control" whose reference solution is not converged is not a
  control; it would write the solver's failure into the curve, which is the
  failure mode Section V-B of the paper is about.

What the paper therefore reports instead is a decomposition that needs no new
arm: the trivial baseline already contains the full attenuation change, so the
question "how much of the plateau does attenuation explain" is answered by
comparing the model's rise with the baseline's rise on the same media.

Writes results/resubmit_gammak_probe.json.

Run:  python code/resubmit_gammak_probe.py
"""
import os
import sys
import json
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import physics as P

DEV = "cpu"     # deliberately CPU: this probe must not contend with training
N = C.N


def main():
    g = torch.Generator().manual_seed(11)
    v = P.make_contrast(N, 8, 1.0, C.MM_REF, g, DEV) * 0.25
    out = dict(task="gammak_probe", n=8, f=12.0, vmax=0.25, device=DEV,
               protocol_note="theta = 0, eight media, tolerance 1e-9; the "
                             "iteration budget is the variable",
               rows=[])
    for gam, tag in ((C.GAMMA, "main protocol gamma=0.05"),
                     (C.GAMMA / 12.0, "gamma*k constant (gamma=0.05/12)")):
        for mi in (10, 40, 200, 800):
            k = torch.full((8,), 2 * np.pi * 12.0, dtype=torch.float64)
            th = torch.zeros(8, dtype=torch.float64)
            t0 = time.time()
            psi, res = P.solve_ls(v, k, th, gam, N, tol=1e-9, maxiter=mi,
                                  device=DEV, return_info=True)
            row = dict(gamma=gam, tag=tag, maxiter=mi,
                       max_res=float(res.max()),
                       seconds=round(time.time() - t0, 2),
                       finite=bool(torch.isfinite(psi).all()))
            out["rows"].append(row)
            print("%-38s maxiter=%4d  res=%.3e  %5.1fs"
                  % (tag, mi, row["max_res"], row["seconds"]), flush=True)
    C.save_json(out, os.path.join(C.RES, "resubmit_gammak_probe.json"))
    print("wrote results/resubmit_gammak_probe.json")


if __name__ == "__main__":
    main()
