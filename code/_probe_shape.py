"""Shape probe for the preconditioned Bi-CGSTAB path (the cost experiment).

The experiment dies inside pc_bicgstab with a broadcast error whose message
names dimension 4, which cannot happen for 3-D fields, so at least one tensor in
this path is 4-D.  This prints the rank of every object the solver touches
rather than guessing which one.
"""
import numpy as np
import torch

import common as C
import data as D
import physics as P
import bench_precond as B
from resubmit_extra import DEV, N, GAMMA

n = 8
vmax = 0.25
seed = 60000
k = torch.full((n,), 2 * np.pi * 4.0, device=DEV)
theta = torch.zeros(n, device=DEV)
g = torch.Generator(device=DEV).manual_seed(seed)
v = P.make_contrast(N, n, 1.0, C.MM_REF, g, DEV) * vmax
inc = P.incident_plane_wave(N, k, theta, DEV)
print("v", tuple(v.shape), "inc", tuple(inc.shape))

Ghat = P.green_symbol(N, k, GAMMA, DEV)
print("Ghat", tuple(Ghat.shape))
k2 = ((k.to(torch.complex128) * (1 + 1j * GAMMA)) ** 2)
print("k2", tuple(k2.shape))
vbar = v.mean(dim=(-2, -1), keepdim=True)
print("vbar", tuple(vbar.shape))
mbar = 1.0 - k2[:, None, None] * Ghat * vbar.to(torch.complex128)[:, None, None] \
    if Ghat.dim() == 3 else 1.0 - k2[:, None, None] * Ghat * vbar
print("mbar", tuple(mbar.shape))


def mv(psi):
    return psi - k2[:, None, None] * torch.fft.ifft2(
        Ghat * torch.fft.fft2(v.to(torch.complex128) * psi))


def papply(rhs):
    print("  papply in", tuple(rhs.shape))
    out = torch.fft.ifft2(torch.fft.fft2(rhs) / mbar)
    print("  papply out", tuple(out.shape))
    return out


print("mv(inc)", tuple(mv(inc.to(torch.complex128)).shape))
x, res, it = B.pc_bicgstab(mv, papply, inc.to(torch.complex128), tol=1e-12,
                           maxiter=3)
print("x", tuple(x.shape), "res", tuple(res.shape))
