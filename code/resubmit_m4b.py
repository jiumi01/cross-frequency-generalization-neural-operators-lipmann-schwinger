import io, json, math, os, sys
import torch
sys.path.insert(0, r'D:\workbudd成果\神经算子求解 Lippmann–Schwinger 积分方程的跨频率泛化研究\code')
from physics import green_symbol, make_contrast, solve_ls, born_approx, incident_plane_wave, bicgstab

torch.set_default_dtype(torch.float64)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
N, GAMMA, CORR, SEED = 64, 0.05, 0.12, 61001
OUT = r'D:\workbudd成果\神经算子求解 Lippmann–Schwinger 积分方程的跨频率泛化研究\results\resubmit_m4.json'

def matvec_factory(v, k):
    Ghat = green_symbol(N, k, GAMMA, DEV)
    k2 = ((k.to(torch.complex128) * (1.0 + 1j * GAMMA)) ** 2)[:, None, None]
    return lambda psi: psi - k2 * torch.fft.ifft2(Ghat * torch.fft.fft2(v.to(torch.complex128) * psi))

res = []
for vmax in (0.25, 1.00):
    gen = torch.Generator(device=DEV).manual_seed(SEED)
    v = make_contrast(N, 1, vmax, CORR, gen, DEV)
    for f in (4.0, 12.0):
        k = torch.tensor([2 * math.pi * f], device=DEV)
        th = torch.tensor([0.5], device=DEV)
        psi_ref = solve_ls(v, k, th, GAMMA, N, tol=1e-13, maxiter=900, device=DEV)
        mv = matvec_factory(v, k)
        psi_inc = incident_plane_wave(N, k, th, DEV)
        u_ref = psi_ref - psi_inc
        den = float(torch.linalg.norm(psi_ref))
        row = dict(vmax=vmax, f=f, krylov=[], born=[])
        for K in (8, 16, 32, 64, 128, 256, 400):
            x, _ = bicgstab(mv, psi_inc, tol=0.0, maxiter=K)
            row['krylov'].append(dict(K=K, gapps=2 * K, err=float(torch.linalg.norm(x - psi_ref) / den)))
        for d in (1, 2, 3, 4):
            psi_b = born_approx(v, k, th, GAMMA, N, order=d, device=DEV)
            row['born'].append(dict(depth=d, gapps=d, err=float(torch.linalg.norm((psi_b - psi_inc) - u_ref) / den)))
        res.append(row)
        print('v=%.2f f=%g' % (vmax, f))
        print('  krylov:', ' '.join('%d:%.2e' % (r['K'], r['err']) for r in row['krylov']))
        print('  born  :', ' '.join('%d:%.2e' % (r['depth'], r['err']) for r in row['born']))
json.dump(res, io.open(OUT, 'w', encoding='utf-8'), indent=1)
print('saved', OUT)
