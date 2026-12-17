import io, json, math, os, sys
import torch
sys.path.insert(0, r'D:\workbudd成果\神经算子求解 Lippmann–Schwinger 积分方程的跨频率泛化研究\code')
from physics import green_symbol, make_contrast, solve_ls, born_approx, incident_plane_wave

torch.set_default_dtype(torch.float64)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
N, GAMMA, CORR, SEED = 64, 0.05, 0.12, 61001
OUT = r'D:\workbudd成果\神经算子求解 Lippmann–Schwinger 积分方程的跨频率泛化研究\results\resubmit_m4.json'

def build(v, k, theta):
    Ghat = green_symbol(N, k, GAMMA, DEV)
    kappa2 = (k.to(torch.complex128) * (1.0 + 1j * GAMMA)) ** 2
    k2 = kappa2[:, None, None]
    def mv(psi):
        return psi - k2 * torch.fft.ifft2(Ghat * torch.fft.fft2(v.to(torch.complex128) * psi))
    return mv, incident_plane_wave(N, k, theta, DEV)

def dot(a, b):
    return torch.sum(a.conj() * b).real

def bicgstab_k(A, b, K):
    x = torch.zeros_like(b); r = b.clone(); rh = b.clone()
    rho_old = torch.ones((), device=b.device); alpha = torch.ones((), device=b.device)
    w = torch.ones((), device=b.device)
    vv = torch.zeros_like(b); p = torch.zeros_like(b)
    napp = 0
    for it in range(K):
        rho = dot(rh, r)
        if it == 0:
            p = r.clone()
        else:
            beta = (rho / rho_old) * (alpha / w)
            p = r + beta * (p - w * vv)
        vv = A(p); napp += 1
        alpha = rho / dot(rh, vv)
        s = r - alpha * vv
        t = A(s); napp += 1
        w = dot(t, s) / dot(t, t)
        x = x + alpha * p + w * s
        r = s - w * t
        rho_old = rho
    return x, napp

def rerr(a, b, nrm):
    return float(torch.linalg.norm(a - b) / torch.linalg.norm(nrm))

res = []
for vmax in (0.25, 1.00):
    gen = torch.Generator(device=DEV).manual_seed(SEED)
    v = make_contrast(N, 1, vmax, CORR, gen, DEV).to(DEV)
    for f in (4.0, 12.0):
        k = torch.tensor([2 * math.pi * f], device=DEV)
        theta = torch.tensor([0.5], device=DEV)
        psi_ref = solve_ls(v, k, theta, GAMMA, N, tol=1e-13, maxiter=900, device=DEV)
        mv, psi_inc = build(v, k, theta)
        u_ref = psi_ref - psi_inc
        x_chk, _ = bicgstab_k(mv, psi_inc, 600)
        row = dict(vmax=vmax, f=f, sanity=rerr(x_chk, psi_ref, psi_ref), krylov=[], born=[])
        for K in (8, 16, 32, 64, 128, 256, 400):
            x, na = bicgstab_k(mv, psi_inc, K)
            row['krylov'].append(dict(K=K, gapps=na, err=rerr(x, psi_ref, psi_ref)))
        for d in range(1, 13):
            psi_b = born_approx(v, k, theta, GAMMA, N, order=d, device=DEV)
            row['born'].append(dict(depth=d, gapps=d, err=rerr(psi_b - psi_inc, u_ref, psi_ref)))
        res.append(row)
        print('v=%.2f f=%g sanity=%.2e  ref_norm=%.3f' % (vmax, f, row['sanity'], float(torch.linalg.norm(psi_ref))))
        print('  krylov:', ' '.join('%d:%.2e' % (r['K'], r['err']) for r in row['krylov']))
        print('  born  :', ' '.join('%d:%.2e' % (r['depth'], r['err']) for r in row['born']))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, io.open(OUT, 'w', encoding='utf-8'), indent=1)
print('saved', OUT)
