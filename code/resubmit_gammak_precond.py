# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""Constant-coefficient Fourier preconditioner for the fixed gamma*k control."""
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import physics as P


def solve_preconditioned(v, k, theta, gamma, vmax, factor, maxiter=300,
                         tol=1e-9, x0=None):
    B, N = v.shape[0], v.shape[1]
    G = P.green_symbol(N, k, gamma, v.device)
    kappa = k.to(torch.complex128) * (1 + 1j * gamma)
    k2 = (kappa ** 2)[:, None, None]
    inc = P.incident_plane_wave(N, k, theta, v.device).to(torch.complex128)
    v0 = factor * vmax
    Minv = 1.0 / (1.0 - k2 * v0 * G)

    def A(x):
        return x - k2 * torch.fft.ifft2(G * torch.fft.fft2(v * x))

    def MinvA(x):
        return torch.fft.ifft2(Minv * torch.fft.fft2(A(x)))

    rhs = torch.fft.ifft2(Minv * torch.fft.fft2(inc))
    x, pres = P.bicgstab(MinvA, rhs, tol=tol, maxiter=maxiter, x0=x0)
    residual = (torch.linalg.norm((inc - A(x)).reshape(B, -1), dim=1) /
                torch.linalg.norm(inc.reshape(B, -1), dim=1))
    return x, residual, pres


def main():
    g = torch.Generator().manual_seed(11)
    v = P.make_contrast(C.N, 8, 1.0, C.MM_REF, g, "cpu") * 0.25
    k = torch.full((8,), 2 * np.pi * 12.0, dtype=torch.float64)
    th = torch.zeros(8, dtype=torch.float64)
    gamma = C.GAMMA / 12.0
    out = dict(task="fixed_gammak_preconditioner_probe", n=8, f=12.0,
               vmax=0.25, gamma=gamma, rows=[])
    for factor in (0.25, 0.5, 1.0, -0.5, 1j):
        t0 = time.time()
        x, res, pres = solve_preconditioned(v, k, th, gamma, 0.25, factor,
                                            maxiter=300)
        row = dict(factor=str(factor), max_residual=float(res.max()),
                   median_residual=float(res.median()),
                   preconditioned_residual=float(pres.max()),
                   finite=bool(torch.isfinite(x).all()),
                   seconds=round(time.time() - t0, 2))
        out["rows"].append(row)
        print(row, flush=True)
    C.save_json(out, os.path.join(C.RES, "resubmit_gammak_precond_probe.json"))


if __name__ == "__main__":
    main()
