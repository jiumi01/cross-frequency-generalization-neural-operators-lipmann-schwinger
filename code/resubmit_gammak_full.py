# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""R3.Q4: converged paired sweep with gamma*k held constant.

The main protocol uses gamma=0.05.  The control uses gamma(f)=0.05/f, which
holds gamma*k fixed relative to f=1.  A constant-coefficient Fourier
preconditioner with v0=vmax/2 makes the low-loss high-frequency systems
tractable.  Every row records the true unpreconditioned backward residual.
"""
import os
import sys
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import physics as P
import data as D
import evaluate as E
from resubmit_gammak_precond import solve_preconditioned


def rel2(pred, ref):
    n = pred.shape[0]
    return (torch.linalg.norm((pred - ref).reshape(n, -1), dim=1) /
            torch.linalg.norm(ref.reshape(n, -1), dim=1))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--seed", type=int, default=60002)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    name = "main_fno_a025_s0"
    ck = os.path.join(C.RUNS, name, "checkpoint.pt")
    model, cfg = E.load_model(ck, args.device)
    emb = cfg["cfg"].get("f_emb", "none")
    no_f = bool(cfg["cfg"].get("no_f", False))
    out_path = os.path.join(C.RES, "resubmit_gammak_full.json")
    out = dict(task="R3.Q4 converged fixed gamma*k sweep", run=name,
               n=args.n, vmax=0.25, seed=args.seed, f_test=C.F_TEST,
               main_gamma=C.GAMMA, control_gamma="0.05/f",
               preconditioner="constant Fourier symbol, v0=vmax/2",
               tolerance=1e-9, maxiter_control=600, rows=[])
    if os.path.exists(out_path) and not args.force:
        old = C.load_json(out_path)
        if old.get("n") == args.n:
            out = old
    for f in C.F_TEST:
        if any(abs(r["f"] - f) < 1e-12 for r in out["rows"]):
            print("[skip] f=%g" % f, flush=True)
            continue
        accum = {k: [] for k in ("model_main", "trivial_main", "res_main",
                                 "model_fixed", "trivial_fixed", "res_fixed")}
        # Draw the full sample once, exactly as sample_batch does, and slice it
        # for solver memory management.  Changing the seed by chunk would break
        # the pairing between frequencies.
        f_all, vmax_all, theta_all = D.sample_params(
            args.n, 1.0, 4.0, 0.25, 0.25, args.seed, args.device, f_fixed=f)
        gen = torch.Generator(device=args.device).manual_seed(args.seed + 7777)
        v_all = P.make_contrast(C.N, args.n, 1.0, C.MM_REF, gen, args.device)
        v_all = v_all * vmax_all[:, None, None]
        for lo in range(0, args.n, args.chunk):
            hi = min(args.chunk + lo, args.n)
            f_t, theta = f_all[lo:hi], theta_all[lo:hi]
            v = v_all[lo:hi]
            k = 2 * np.pi * f_t
            inc = P.incident_plane_wave(C.N, k, theta, args.device).to(torch.complex128)
            psi_main, res_main = P.solve_ls(v, k, theta, C.GAMMA, C.N,
                                            tol=1e-9, maxiter=900,
                                            device=args.device, return_info=True)
            gamma_fixed = C.GAMMA / f
            psi_fixed, res_fixed, _ = solve_preconditioned(
                v, k, theta, gamma_fixed, 0.25, 0.5, maxiter=600, tol=1e-9)
            # The stopping rule acts on the preconditioned residual.  Tighten
            # it until the residual of the original LS system meets the stated
            # reference tolerance; the latter is what enters the audit record.
            for tighter in (1e-10, 1e-11, 1e-12):
                if float(res_fixed.max()) <= 1e-9:
                    break
                psi_fixed, res_fixed, _ = solve_preconditioned(
                    v, k, theta, gamma_fixed, 0.25, 0.5, maxiter=600,
                    tol=tighter, x0=psi_fixed)
            if float(res_fixed.max()) > 1e-9:
                raise RuntimeError("fixed-gamma*k residual above 1e-9 at f=%g: %.3e" %
                                   (f, float(res_fixed.max())))
            x, _ = E.build(C.N, k, theta, v, args.device, emb=emb, no_f=no_f)
            pred = model(x)
            u = torch.complex(pred[:, 0], pred[:, 1])
            psi_hat = inc + u
            accum["model_main"].append(rel2(psi_hat, psi_main).cpu().numpy())
            accum["trivial_main"].append(rel2(inc, psi_main).cpu().numpy())
            accum["res_main"].append(res_main.cpu().numpy())
            accum["model_fixed"].append(rel2(psi_hat, psi_fixed).cpu().numpy())
            accum["trivial_fixed"].append(rel2(inc, psi_fixed).cpu().numpy())
            accum["res_fixed"].append(res_fixed.cpu().numpy())
        vals = {k: np.concatenate(vv) for k, vv in accum.items()}
        row = dict(f=f, gamma_fixed=C.GAMMA / f)
        for key, val in vals.items():
            row[key + "_mean"] = float(val.mean())
            row[key + "_q90"] = float(np.quantile(val, 0.9))
            row[key + "_max"] = float(val.max())
        out["rows"].append(row)
        out["rows"].sort(key=lambda r: r["f"])
        C.save_json(out, out_path)
        print("f=%4.2f model %.4f -> %.4f; trivial %.4f -> %.4f; "
              "max residual %.2e / %.2e" %
              (f, row["model_main_mean"], row["model_fixed_mean"],
               row["trivial_main_mean"], row["trivial_fixed_mean"],
               row["res_main_max"], row["res_fixed_max"]), flush=True)
    np.savez_compressed(os.path.join(C.RES, "resubmit_gammak_full_summary.npz"),
                        f=np.array([r["f"] for r in out["rows"]]),
                        model_main=np.array([r["model_main_mean"] for r in out["rows"]]),
                        model_fixed=np.array([r["model_fixed_mean"] for r in out["rows"]]),
                        trivial_main=np.array([r["trivial_main_mean"] for r in out["rows"]]),
                        trivial_fixed=np.array([r["trivial_fixed_mean"] for r in out["rows"]]))
    print("wrote results/resubmit_gammak_full.json")


if __name__ == "__main__":
    main()
