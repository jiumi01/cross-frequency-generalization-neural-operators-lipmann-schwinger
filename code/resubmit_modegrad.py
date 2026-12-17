# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""R2.5: per-mode gradient norms at the trained reference checkpoint.

This is a trained-state probe, not a reconstruction of the optimization
trajectory.  Sixty-four in-band training samples are backpropagated in batches
of four without gradient clipping or an optimizer step.  Both Fourier weight
banks and all four spectral layers are accumulated.
"""
import os
import sys
import json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import data as D
import evaluate as E
import physics as P
from train import rel_l2


def main():
    torch.set_num_threads(4)
    name = "main_fno_a025_s0"
    model, ck = E.load_model(os.path.join(C.RUNS, name, "checkpoint.pt"), "cpu")
    model.train()
    model.zero_grad(set_to_none=True)
    data_path = ck["cfg"]["data"]
    if os.path.isdir(data_path):
        # chunk files may be numbered with 3 or 4 digits; take the first one.
        import glob as _glob
        chunks = sorted(_glob.glob(os.path.join(data_path, "chunk_*.npz")))
        if not chunks:
            raise FileNotFoundError("no chunk_*.npz in %s" % data_path)
        data_path = chunks[0]
    cache = np.load(data_path)
    take = np.linspace(0, len(cache["f"]) - 1, 64, dtype=int)
    v = torch.from_numpy(cache["v"][take]).float()
    psi = torch.from_numpy(cache["psi"][take]).to(torch.complex64)
    k = torch.from_numpy(cache["k"][take]).float()
    theta = torch.from_numpy(cache["theta"][take]).float()
    f = torch.from_numpy(cache["f"][take]).float()
    modes = ck["cfg"]["modes"]
    yy, xx = np.meshgrid(np.arange(modes), np.arange(modes), indexing="ij")
    radial = np.rint(np.sqrt(xx ** 2 + yy ** 2)).astype(int)
    grad_sq = {}
    with torch.enable_grad():
        for lo in range(0, 64, 4):
            sl = slice(lo, lo + 4)
            inc = P.incident_plane_wave(C.N, k[sl], theta[sl], "cpu").to(torch.complex64)
            x = D.build_inputs(v[sl], inc, f[sl], emb=ck["cfg"].get("f_emb", "none"),
                               no_f=ck["cfg"].get("no_f", False))
            out = model(x)
            u = torch.complex(out[:, 0], out[:, 1])
            loss = rel_l2(inc + u, psi[sl]).mean()
            loss.backward()
            for layer, sp in enumerate(model.sp):
                for bank in ("w1", "w2"):
                    param = getattr(sp, bank)
                    key = "layer%d_%s" % (layer, bank)
                    grad_sq[key] = grad_sq.get(key, 0) + param.grad.detach().numpy() ** 2
            model.zero_grad(set_to_none=True)
            print("batch %d/16 loss=%.6f" % (lo // 4 + 1, float(loss)), flush=True)
    # Sum over channels and real/imaginary parts, leaving one value per mode.
    per_mode = np.zeros((modes, modes), dtype=np.float64)
    for g in grad_sq.values():
        per_mode += g.sum(axis=(0, 1, 4))
    per_mode = np.sqrt(per_mode)
    rows = []
    for r in sorted(np.unique(radial)):
        vals = per_mode[radial == r]
        rows.append(dict(r=int(r), n_modes=int(len(vals)),
                         mean=float(vals.mean()), median=float(np.median(vals)),
                         q90=float(np.quantile(vals, 0.9)), max=float(vals.max()),
                         nonzero_fraction=float(np.mean(vals > 0))))
    bands = {}
    for label, mask in (("r<4", radial < 4),
                        ("4<=r<8", (radial >= 4) & (radial < 8)),
                        ("8<=r<12", (radial >= 8) & (radial < 12)),
                        ("r>=12", radial >= 12)):
        vals = per_mode[mask]
        bands[label] = dict(n_modes=int(len(vals)), mean=float(vals.mean()),
                            median=float(np.median(vals)),
                            q90=float(np.quantile(vals, 0.9)),
                            nonzero_fraction=float(np.mean(vals > 0)))
    out = dict(task="R2.5 trained-state per-mode gradient probe", run=name,
               n_samples=64, batch_size=4, clipping=False, optimizer_step=False,
               modes=modes, layers=4, banks=["w1", "w2"],
               frequency_range=[float(f.min()), float(f.max())],
               bands=bands, rows=rows)
    C.save_json(out, os.path.join(C.RES, "resubmit_modegrad.json"))
    np.savez_compressed(os.path.join(C.RES, "resubmit_modegrad_permode.npz"),
                        per_mode=per_mode, radial=radial)
    print(json.dumps(bands, indent=2))


if __name__ == "__main__":
    main()
