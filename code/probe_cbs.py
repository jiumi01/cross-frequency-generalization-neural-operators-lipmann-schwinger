# Author: Longgang Wang
"""R3.Q6 / M4: convergent Born series (Osnabrugge et al., JCP 2016 [33]).

This implements the actual preconditioned Neumann iteration of [33] on the
same discrete periodic Lippmann--Schwinger operator used throughout the paper.
It is NOT the truncated Born series (which diverges at high contrast) and NOT
a Krylov method.

Discrete mapping
----------------
The benchmark solves  (I - kappa^2 G v) psi = psi_inc,  G = F^-1[1/(XI^2-kappa^2)]F.
Multiplying by G^-1 gives  (XI^2 - kappa^2) psi = kappa^2 v psi + b,  with
b = (XI^2 - kappa^2) psi_inc in Fourier space.  Introduce an absorber tau:
    (XI^2 - kappa^2 - i tau) psi = V psi + b,   V = kappa^2 v - i tau.
With G0 = F^-1[1/(XI^2-kappa^2-i tau)]F this is psi = G0(V psi + b), the exact
form of eq. (5) of [33].  Following [33] eqs. (9)-(13):
    gamma = i V / tau,   M = gamma G0 V - gamma + 1,
    psi_0 = gamma G0 b,  psi_{k+1} = M psi_k + gamma G0 b.
The convergence condition [33] eq. (11), tau >= max|kappa^2 v|, is met by
tau = |kappa^2| * v_max (verified: the unpreconditioned r by the residual
record decreases monotonically).

One CBS iteration costs one forward + one inverse FFT, i.e. one FFT pair, the
same accounting as one Born order and half a Bi-CGSTAB iteration in the equal-
cost table.  The initial G0 b uses one additional pair.

Run: python code/probe_cbs.py --self-test   (small convergence check)
     python code/probe_cbs.py               (full 200-media sweep)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import data as D
import physics as P


def rel2(pred, ref):
    n = pred.shape[0]
    return (torch.linalg.norm((pred - ref).reshape(n, -1), dim=1) /
            torch.linalg.norm(ref.reshape(n, -1), dim=1))


def cbs_solve(v, k_arr, theta_arr, gamma_our, N, n_iter, device="cpu",
              tau_factor=1.0, return_info=False):
    """Convergent Born series, one FFT pair per iteration."""
    v = v.to(torch.complex128)
    kappa = k_arr.to(torch.complex128) * (1.0 + 1j * gamma_our)
    kappa2 = (kappa ** 2)[:, None, None]            # (B,1,1)
    idx = P.mode_indices(N, device, torch.float64)
    kx = 2.0 * np.pi * idx
    XI2 = (kx[:, None] ** 2 + kx[None, :] ** 2).to(torch.complex128)[None]

    # absorbing shift: tau >= max |kappa^2 v| (eq. 11 of [33])
    tau = (torch.abs(kappa2) * v.reshape(v.shape[0], -1).abs().amax(dim=1)
           .reshape(-1, 1, 1) * tau_factor).to(torch.complex128)
    tau = tau.real  # scalar per sample, real positive

    G0hat = 1.0 / (XI2 - kappa2 - (1j * tau)[:, None, None])
    V = kappa2 * v - (1j * tau)[:, None, None] * torch.ones_like(v)
    pre = 1j * V / tau[:, None, None]                # gamma in [33]

    inc = P.incident_plane_wave(N, k_arr, theta_arr, device).to(torch.complex128)
    # b = (XI^2 - kappa^2) psi_inc ; G0 b obtained with one FFT pair
    bhat = (XI2 - kappa2) * torch.fft.fft2(inc)
    G0b = torch.fft.ifft2(G0hat * bhat)
    psi = pre * G0b
    psis = [psi]
    for _ in range(n_iter):
        # M psi = psi + pre * (G0 V psi - psi)
        Vp = V * psi
        G0Vp = torch.fft.ifft2(G0hat * torch.fft.fft2(Vp))
        psi = psi + pre * (G0Vp - psi) + pre * G0b
        psis.append(psi)
    if return_info:
        return psi, torch.stack(psis, dim=0)
    return psi


def make_draw(n, vmax, seed, device):
    ft, vt, theta = D.sample_params(n, 1.0, 4.0, vmax, vmax, seed, device,
                                    f_fixed=4.0)
    gen = torch.Generator(device=device).manual_seed(int(seed) + 7777)
    v = P.make_contrast(C.N, n, 1.0, C.MM_REF, gen, device) * vmax
    return v, theta


def self_test(device="cpu"):
    n, vmax, seed = 8, 1.00, 60001
    v, theta = make_draw(n, vmax, seed, device)
    f = 12.0
    k = torch.full((n,), 2 * np.pi * f, device=device)
    psi_ref = P.solve_ls(v, k, theta, C.GAMMA, C.N, tol=1e-10, maxiter=900,
                         device=device)
    psi, hist = cbs_solve(v, k, theta, C.GAMMA, C.N, 24, device,
                          return_info=True)
    e = [float(rel2(p, psi_ref).mean()) for p in hist]
    print("[self-test] vmax=1.00 f=12 errors by iteration:")
    for i, x in enumerate(e):
        print("  it=%2d error=%.6e" % (i, x))
    mono = all(e[i + 1] <= e[i] * (1 + 1e-9) for i in range(len(e) - 1))
    # The 8-iteration budget is not expected to converge at v_max=1; the
    # implementation is validated by monotone decrease plus convergence of a
    # long run to the Bi-CGSTAB reference, not by an 8-step threshold.
    psi_long = cbs_solve(v, k, theta, C.GAMMA, C.N, 400, device)
    e_long = float(rel2(psi_long, psi_ref).mean())
    print("[self-test] monotone:", mono,
          "error after 24 it: %.3e" % e[-1],
          "error after 400 it: %.3e" % e_long)
    return mono and e_long < 1e-3 and e[-1] < e[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        ok = self_test(args.device)
        raise SystemExit(0 if ok else 1)

    out_path = os.path.join(C.RES, "cbs_equal_budget.json")
    if os.path.exists(out_path) and not args.force:
        out = C.load_json(out_path)
        if out.get("n") != args.n:
            raise SystemExit("existing CBS result has different n; use --force")
    else:
        out = dict(task="R3.Q6/M4 convergent Born series equal-budget comparison",
                   n=args.n, gamma=C.GAMMA, fft_per_iteration=1,
                   fft_initial=1, reference="Bi-CGSTAB tol=1e-9",
                   tau_rule="tau = |kappa^2| * v_max (eq. 11 of [33])",
                   contrasts={})
    for vmax in (0.25, 1.00):
        key = "%.2f" % vmax
        out["contrasts"][key] = dict(vmax=vmax, rows={})
        vi = C.VMAX_LIST.index(vmax)
        v, theta = make_draw(args.n, vmax, 60000 + vi, args.device)
        for f in (4.0, 5.0, 6.0, 8.0, 12.0):
            if ("%.2f" % f) in out["contrasts"][key]["rows"]:
                print("[skip] v=%.2f f=%.1f" % (vmax, f), flush=True)
                continue
            k = torch.full((args.n,), 2 * np.pi * f, device=args.device)
            psi_ref = P.solve_ls(v, k, theta, C.GAMMA, C.N, tol=1e-9,
                                 maxiter=900, device=args.device)
            inc = P.incident_plane_wave(C.N, k, theta, args.device)
            dn = torch.linalg.norm(psi_ref.reshape(args.n, -1), dim=1)
            inc_err = float((torch.linalg.norm(
                (inc.to(torch.complex128) - psi_ref).reshape(args.n, -1),
                dim=1) / dn).mean())
            _, hist = cbs_solve(v, k, theta, C.GAMMA, C.N, 8, args.device,
                                return_info=True)
            row = dict(f=f, trivial=inc_err, cbs=[])
            for it, p in enumerate(hist):
                e = rel2(p, psi_ref)
                row["cbs"].append(dict(iterations=it,
                                       fft=(1 + it),
                                       err=float(e.mean()),
                                       err_q90=float(np.quantile(e, 0.9))))
            out["contrasts"][key]["rows"]["%.2f" % f] = row
            C.save_json(out, out_path)
            print("v=%.2f f=%4.1f CBS(8)=%.4f trivial=%.4f" %
                  (vmax, f, row["cbs"][-1]["err"], inc_err), flush=True)
    C.save_json(out, out_path)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
