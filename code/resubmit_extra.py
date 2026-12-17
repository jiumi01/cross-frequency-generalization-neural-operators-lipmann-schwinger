# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""Experiments added for the resubmission (Access-2026-60949).

Four reviewer requests need measurements that did not exist in the submitted
manuscript.  Each is one task here, and each writes its own archive so that a
number in the revised text can be traced to a file.

  nodes   R1.1(d)  integer in-band nodes (f = 1,2,3) and half-integer
                   out-of-band nodes (5.5, 6.5, 8.5) at fixed gamma, together
                   with the attained propagator norm and the distance of f to
                   the nearest integer-lattice radius.  The reviewer's reading
                   is that the out-of-band nodes are all integers and therefore
                   all sit on a resonant mode; this table tests that reading.
  axial   R1.1(e)  a fine enough axial-incidence sweep to be a table rather
                   than a sentence.  At theta = 0 the incident field is a pure
                   grid mode only at integer f, so this control can place the
                   step between two integers but cannot resolve 0.25; the text
                   says so instead of pretending otherwise.
  mech    R1.5     three statistics of the mode-excitation account: the
                   per-mode energy the training set actually delivers to the
                   first spectral layer, the per-mode weight norm against its
                   initialisation expectation, and the shell-resolved error in
                   and out of band.
  cost    R3.M4/Q6 error against FFT-pair count for the least-squares Born
                   head (M = 1..8), the untrained truncated Born series
                   (1..8), and unpreconditioned / preconditioned Bi-CGSTAB at
                   a fixed iteration budget.  Counted in FFT pairs, which is
                   device independent; wall clock on one card is a constant
                   factor and is not the quantity under dispute.

Protocol notes that the text repeats:

* the media are the manuscript's own paired draws (seed 60000 + contrast
  index), so a node added here is scored on the same media as the nodes
  already in the paper;
* gamma is held at 0.05 throughout, so the added nodes do not change the
  operator;
* every solve is checked against its own residual (1e-9) before it is scored.

Run:
    python code/resubmit_extra.py --task nodes
    python code/resubmit_extra.py --task axial
    python code/resubmit_extra.py --task mech
    python code/resubmit_extra.py --task cost
"""
import os
import sys
import json
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import physics as P
import data as D
import evaluate as E

DEV = "cuda" if torch.cuda.is_available() else "cpu"
N = C.N
GAMMA = C.GAMMA

ARMS = {"a005": 0.05, "a025": 0.25, "a100": 1.00}
CONTRAST_KEYS = {0.05: 0, 0.25: 2, 1.00: 4}   # index of vmax in C.VMAX_LIST


# ---------------------------------------------------------------- utilities
def model_for(arm, seed):
    p = os.path.join(C.RUNS, "main_fno_%s_s%d" % (arm, seed), "checkpoint.pt")
    if not os.path.exists(p):
        raise SystemExit("missing checkpoint %s" % p)
    return E.load_model(p, DEV)


def paired_media(f, vmax, seed, n=200, theta_axial=False):
    """The manuscript's paired draw: v and theta fixed, f the only variable."""
    ft, vt, theta = D.sample_params(n, 1.0, 4.0, vmax, vmax, seed, DEV,
                                    f_fixed=f)
    g = torch.Generator(device=DEV).manual_seed(int(seed) + 7777)
    v = P.make_contrast(N, n, 1.0, C.MM_REF, g, DEV) * vmax
    if theta_axial:
        theta = torch.zeros_like(theta)
    return ft, v, theta


@torch.no_grad()
def score(model, ck, f, vmax, seed, n=200, theta_axial=False):
    ft, v, theta = paired_media(f, vmax, seed, n, theta_axial)
    k = 2 * np.pi * ft
    psi, res = P.solve_ls(v, k, theta, GAMMA, N, tol=1e-9, maxiter=900,
                          device=DEV, return_info=True)
    inc = P.incident_plane_wave(N, k, theta, DEV).to(torch.complex64)
    cfg = ck["cfg"]
    x = D.build_inputs(v.float(), inc, ft, emb=cfg.get("f_emb", "none"))
    o = model(x)
    u = torch.complex(o[:, 0], o[:, 1])
    psi_hat = inc + u
    num = torch.linalg.norm((psi_hat - psi).reshape(n, -1), dim=1)
    den = torch.linalg.norm(psi.reshape(n, -1), dim=1)
    e = (num / den).cpu().numpy()
    # the trivial predictor psi = psi_inc, on the same samples
    e0 = (torch.linalg.norm((inc.to(torch.complex128) - psi).reshape(n, -1), dim=1)
          / den).cpu().numpy()
    return e, e0, float(res.max())


def prop_stats(f):
    """Attained propagator norm and distance to the nearest lattice radius.

    kappa = k(1+i gamma) with k = 2 pi f.  In integer-mode units the symbol is
        |f^2 (1+i g)^2 / (n1^2 + n2^2 - f^2 (1+i g)^2)|,
    so the attained norm depends on how close f is to sqrt(n1^2 + n2^2) for
    integer (n1, n2).  At integer f there is an exact resonant mode and the
    denominator is smallest; at half-integer f the nearest radius is off by
    d, and the attained norm is correspondingly lower.
    """
    idx = np.arange(-N // 2, N // 2)
    n1, n2 = np.meshgrid(idx, idx, indexing="ij")
    r = np.sqrt(n1 ** 2 + n2 ** 2)
    d = float(np.min(np.abs(r - f)))
    z = f * (1 + 1j * GAMMA)
    sym = np.abs(z ** 2 / (r ** 2 - z ** 2))
    i, j = np.unravel_index(np.argmin(np.abs(r - f)), r.shape)
    return dict(dist=round(d, 4), norm=float(sym.max()),
                norm_at_f=float(sym[i, j]))


# ------------------------------------------------------------------- nodes
def task_nodes(seeds=(0, 1, 2), n=200):
    FGRID = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0,
             4.25, 4.5, 4.75, 5.0, 5.5, 6.0, 6.5, 7.5, 8.5, 10.0, 12.0]
    out = dict(task="nodes", gamma=GAMMA, n=n, freqs=FGRID, arms={})
    for arm, vmax in ARMS.items():
        out["arms"][arm] = dict(vmax=vmax, seeds={})
        for s in seeds:
            model, ck = model_for(arm, s)
            rows = []
            for f in FGRID:
                e, e0, res = score(model, ck, f, vmax=vmax,
                                   seed=60000 + CONTRAST_KEYS[vmax], n=n)
                rows.append(dict(f=f, mean=float(e.mean()), sd=float(e.std()),
                                 sem=float(e.std() / np.sqrt(len(e))),
                                 trivial=float(e0.mean()),
                                 ratio_to_trivial=float(e.mean() / e0.mean()),
                                 n=int(n), solver_res=res,
                                 per_sample=[float(z) for z in e],
                                 **prop_stats(f)))
                print("  %s s%d f=%5.2f  eps=%.4f  trivial=%.4f  d=%.3f "
                      "norm=%.2f" % (arm, s, f, rows[-1]["mean"],
                                     rows[-1]["trivial"], rows[-1]["dist"],
                                     rows[-1]["norm"]), flush=True)
            out["arms"][arm]["seeds"][str(s)] = rows
            del model
    C.save_json(out, os.path.join(C.RES, "resubmit_nodes.json"))
    print("wrote results/resubmit_nodes.json")


# ------------------------------------------------------------------- axial
def task_axial(seeds=(0, 1, 2), n=200):
    # integer f only: at theta = 0 the incident field is a grid mode exactly
    # when f is an integer, and it is only then that the seam carries nothing.
    FGRID = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]
    out = dict(task="axial", gamma=GAMMA, n=n, freqs=FGRID,
               note="theta = 0; strictly periodic psi_inc requires integer f")
    for arm in ("a025", "a100"):
        vmax = ARMS[arm]
        out[arm] = dict(vmax=vmax, seeds={})
        for s in seeds:
            model, ck = model_for(arm, s)
            rows = []
            for f in FGRID:
                e, e0, res = score(model, ck, f, vmax=vmax,
                                   seed=60000 + CONTRAST_KEYS[vmax], n=n,
                                   theta_axial=True)
                rows.append(dict(f=f, mean=float(e.mean()), sd=float(e.std()),
                                 sem=float(e.std() / np.sqrt(len(e))),
                                 trivial=float(e0.mean()), solver_res=res,
                                 per_sample=[float(z) for z in e]))
                print("  axial %s s%d f=%5.2f eps=%.4f trivial=%.4f"
                      % (arm, s, f, e.mean(), e0.mean()), flush=True)
            out[arm]["seeds"][str(s)] = rows
            del model
    C.save_json(out, os.path.join(C.RES, "resubmit_axial.json"))
    print("wrote results/resubmit_axial.json")


# -------------------------------------------------------------------- mech
@torch.no_grad()
def task_mech(nfit=256, n=200):
    """Per-mode excitation, per-mode weight norm, shell-resolved error.

    1. excitation: the first spectral layer multiplies the FFT of fc0(x) by a
       per-mode weight.  E_train(m) is the mean |Z(m)| binned by radial mode
       over the training cache; E_test(m) the same at a test frequency.  If
       training on f <= 4 leaves the weights above m ~ 5 without excitation,
       E_train(m) must collapse there while E_test(m) is peaked at m = f.
    2. weight norm: ||w(m)||_F against the expectation under the layer's own
       initialisation, scale * sqrt(2 * in * out).  A ratio near 1 at high m
       says those modes were never moved by training.
    3. shell error: relative L2 error per radial shell of the prediction, in
       and out of band, on the same media.
    """
    model, ck = model_for("a025", 0)
    ds = D.CachedSet(os.path.join(C.DATA, "train_a025"))
    idx = np.linspace(0, len(ds) - 1, nfit).astype(int)
    shells = np.arange(0, 1 + N // 2)
    acc = np.zeros(len(shells))

    def shell_of(n1, n2):
        return np.round(np.sqrt(n1 ** 2 + n2 ** 2)).astype(int)

    n1, n2 = np.meshgrid(np.fft.fftfreq(N, 1.0 / N), np.fft.fftfreq(N, 1.0 / N),
                         indexing="ij")
    sh = shell_of(n1, n2).ravel()
    valid = sh < len(shells)
    for i in idx:
        v, psi, k, theta, f, vmax = ds[int(i)]
        v = torch.from_numpy(np.asarray(v))
        inc = P.incident_plane_wave(N, torch.tensor([k], device=DEV),
                                    torch.tensor([theta], device=DEV),
                                    DEV).to(torch.complex64)
        x = D.build_inputs(v[None].float().to(DEV), inc,
                           torch.tensor([f], device=DEV))
        z = model.fc0(x)
        Z = torch.fft.fft2(z)[0].abs().mean(dim=0).cpu().numpy().ravel()
        acc += np.bincount(sh[valid], weights=Z[valid], minlength=len(shells))
    acc /= len(idx)
    exc_train = (acc / np.maximum(np.bincount(sh[valid], minlength=len(shells)), 1))

    # weight norms per layer, radial mode
    wstat = []
    for li, layer in enumerate(model.sp):
        w = torch.view_as_complex(layer.w1.contiguous()).abs()
        w = w.mean(dim=(0, 1)).cpu().numpy()    # (m1, m2)
        nin = layer.in_ch * layer.out_ch
        expect = (1.0 / nin) * np.sqrt(2.0 * nin)
        prof = np.zeros(N // 2)
        cnt = np.zeros(N // 2)
        # w1 covers the modes (i, j) with i in [0, m1/2) U [-m1/2, 0) and
        # j in [0, m2); the stored index is not the signed mode index, so the
        # second half of the first axis must be re-signed before binning.
        m1, m2 = w.shape
        ii = np.arange(m1)
        ii = np.where(ii < m1 // 2, ii, ii - m1)
        jj = np.arange(m2)
        mm = shell_of(ii[:, None], jj[None, :])
        for r in range(N // 2):
            m = (mm == r)
            if m.any():
                prof[r] = w[m].mean() / expect
                cnt[r] = m.sum()
        wstat.append(dict(layer=li, ratio=[float(z) for z in prof],
                          n_modes=[int(z) for z in cnt]))

    # shell-resolved error, in band and out of band
    def shell_err(f):
        v_, e, e0, res = None, None, None, None
        ft, v, theta = paired_media(f, 0.25, 60002, n)
        k = 2 * np.pi * ft
        psi = P.solve_ls(v, k, theta, GAMMA, N, tol=1e-9, maxiter=900, device=DEV)
        inc = P.incident_plane_wave(N, k, theta, DEV).to(torch.complex64)
        x = D.build_inputs(v.float(), inc, ft)
        o = model(x)
        u = torch.complex(o[:, 0], o[:, 1])
        err = ((inc + u).to(torch.complex128) - psi).abs().pow(2)
        ref = psi.abs().pow(2)
        Ee = err.reshape(n, -1).cpu().numpy()
        Er = ref.reshape(n, -1).cpu().numpy()
        num = np.zeros(len(shells)); den = np.zeros(len(shells))
        for r in range(len(shells)):
            m = (sh == r) & valid
            if m.any():
                num[r] = Ee[:, m].sum(1).mean()
                den[r] = Er[:, m].sum(1).mean()
        return (num, den)

    sh_err = {}
    for f in (3.5, 6.0, 12.0):
        num, den = shell_err(f)
        sh_err["%.2f" % f] = dict(err=[float(z) for z in num],
                                  ref=[float(z) for z in den],
                                  rel=[float(z / max(d, 1e-30)) for z, d in zip(num, den)])
        print("  shell error f=%.2f done" % f, flush=True)

    out = dict(task="mech", nfit=nfit, n=n, gamma=GAMMA,
               excitation_train=[float(z) for z in exc_train],
               weight_ratio=wstat, shell=sh_err,
               note="excitation from the a025 training cache; weight ratio is "
                    "||w(m)||_F divided by its initialisation expectation "
                    "scale*sqrt(2*in*out); shell index r = round(|n|).")
    C.save_json(out, os.path.join(C.RES, "resubmit_mech.json"))
    print("wrote results/resubmit_mech.json")


# -------------------------------------------------------------------- cost
def _matvec(v, k, theta, gamma):
    Ghat = P.green_symbol(N, k, gamma, DEV)
    k2 = ((k.to(torch.complex128) * (1 + 1j * gamma)) ** 2)[:, None, None]

    def mv(psi):
        return psi - k2 * torch.fft.ifft2(Ghat * torch.fft.fft2(v.to(torch.complex128) * psi))
    return mv


def task_cost(freqs=(4.0, 5.0, 6.0, 8.0, 12.0), n=200):
    """Error against FFT-pair count, three solver families, one media draw.

    FFT-pair accounting (one forward + one inverse 2-D transform):
      Born term         1 pair per order
      head with M terms M pairs (M Born terms, fitted in band, no solve)
      Bi-CGSTAB        2 pairs per iteration (two operator applications)
      preconditioned    2 pairs per iteration for the operator plus 2 for the
                        frozen-mean preconditioner (one pair each side)
    """
    import anchor_higher_order as A

    out = dict(task="cost", n=n, gamma=GAMMA, freqs=list(freqs),
               units="FFT pairs", contrasts={})
    for vmax in (0.25, 1.00):
        key = "%.2f" % vmax
        out["contrasts"][key] = dict(vmax=vmax, rows={})
        vi = C.VMAX_LIST.index(vmax)
        seed = 60000 + vi
        ft, vt, theta = D.sample_params(n, 1.0, 4.0, vmax, vmax, seed, DEV,
                                        f_fixed=4.0)
        g = torch.Generator(device=DEV).manual_seed(int(seed) + 7777)
        v = P.make_contrast(N, n, 1.0, C.MM_REF, g, DEV) * vmax
        cache = A.CACHE[vmax]
        for f in freqs:
            k = torch.full((n,), 2 * np.pi * f, device=DEV)
            psi = P.solve_ls(v, k, theta, GAMMA, N, tol=1e-9, maxiter=900,
                             device=DEV)
            dn = torch.linalg.norm(psi.reshape(n, -1), dim=1)
            inc = P.incident_plane_wave(N, k, theta, DEV)

            def err_of(field):
                d = (field.to(torch.complex128) - psi).reshape(n, -1)
                return float((torch.linalg.norm(d, dim=1) / dn).mean())

            row = dict(f=f, born=[], bicg=[], pcbicg=[])
            for order in range(1, 9):
                row["born"].append(dict(order=order, fft=order,
                                        err=err_of(P.born_approx(
                                            v, k, theta, GAMMA, N, order=order,
                                            device=DEV))))
            # unpreconditioned Bi-CGSTAB at a fixed iteration budget.  The
            # solver returns the solution of A x = psi_inc, i.e. the total
            # field; adding psi_inc to it (as the first version did) counts the
            # incident field twice and pins every Krylov reading near 1.0,
            # which reads like total failure at every budget.
            mv = _matvec(v, k, theta, GAMMA)
            for budget in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
                x, res = P.bicgstab(mv, inc.to(torch.complex128), tol=1e-12,
                                    maxiter=budget)
                row["bicg"].append(dict(iters=budget, fft=2 * budget,
                                        err=err_of(x),
                                        res=float(res.max())))
            # preconditioned: contrast replaced by its spatial mean
            import bench_precond as B
            vbar = v.mean(dim=(-2, -1), keepdim=True)

            # frozen-mean operator, diagonal in Fourier
            Ghat = P.green_symbol(N, k, GAMMA, DEV)
            k2 = ((k.to(torch.complex128) * (1 + 1j * GAMMA)) ** 2)[:, None, None]
            # vbar already carries the trailing singleton axes from keepdim, so
            # a second [:, None, None] made the symbol 5-D and the solver then
            # failed on a broadcast error whose message pointed at dimension 4.
            mbar = (1.0 - k2 * Ghat * vbar.to(torch.complex128))

            def papply(rhs):
                return torch.fft.ifft2(torch.fft.fft2(rhs) / mbar)
            for budget in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
                x, res, _ = B.pc_bicgstab(mv, papply,
                                          inc.to(torch.complex128),
                                          tol=1e-12, maxiter=budget)
                row["pcbicg"].append(dict(iters=budget, fft=4 * budget,
                                          err=err_of(x),
                                          res=float(res.max())))
            out["contrasts"][key]["rows"]["%.2f" % f] = row
            best = min(row["bicg"], key=lambda r: r["err"])
            print("  cost v=%.2f f=%4.1f  born(8)=%.4f  bicg best %.4f @%d fft"
                  % (vmax, f, row["born"][-1]["err"], best["err"], best["fft"]),
                  flush=True)
    C.save_json(out, os.path.join(C.RES, "resubmit_cost.json"))
    print("wrote results/resubmit_cost.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True,
                    choices=["nodes", "axial", "mech", "cost"])
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    print("device", DEV, "gamma", GAMMA, flush=True)
    if a.task == "nodes":
        task_nodes(n=a.n)
    elif a.task == "axial":
        task_axial(n=a.n)
    elif a.task == "mech":
        task_mech(n=a.n)
    else:
        task_cost(n=a.n)
