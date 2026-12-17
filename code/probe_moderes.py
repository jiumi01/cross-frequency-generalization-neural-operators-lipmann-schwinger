# Author: Longgang Wang
"""Mode-resolved error: which radial band carries the out-of-band error?

Reviewer #1, concern 5 asks for a mode-resolved error in addition to the
per-mode weight statistics.  The per-cell archives (results/percell_*.npz)
store only scalar errors, so this has to re-run the forward pass.  No training
is involved: one checkpoint, one draw of paired media per frequency, and the
2-D spectrum of the error field binned by radial mode index.

Three shares are reported per band, all averaged over the same 200 media:

  ref_share  energy of the reference field in the band / total reference energy
  err_share  energy of the error field in the band / total error energy
  ratio      err_share / ref_share   (>1: the band carries more error than its
                                      share of the signal; =1: error is spread
                                      in proportion to the signal)

The last one is the quantity that answers the question.  If the failure were
confined to the injected modes near r ~ f, ratio would peak there and be small
elsewhere; if the error is spread, ratio stays near unity across the retained
range.

Run: python code/probe_moderes.py  ->  results/mode_resolved.json
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import data as D
from evaluate import build, load_model

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = os.path.join(C.RUNS, "main_fno_a025_s0", "checkpoint.pt")
FREQS = [4.0, 5.0, 8.0, 12.0]
VMAX = 0.25
N_MEDIA = 200
BANDS = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 12), (12, 20), (20, 33)]


def radial_index(n):
    k = np.fft.fftshift(np.fft.fftfreq(n) * n).astype(np.int64)
    kx, ky = np.meshgrid(k, k, indexing="xy")
    return np.sqrt(kx ** 2 + ky ** 2)


def band_masks(r, bands):
    return [(r >= lo) & (r < hi) for lo, hi in bands]


def main():
    model, ck = load_model(CKPT, DEV)
    cfg = ck["cfg"]
    emb = cfg.get("f_emb", "none")
    no_f = bool(cfg.get("no_f", False))
    r = radial_index(C.N)
    masks = band_masks(r, BANDS)
    out = {
        "task": "mode_resolved_error",
        "checkpoint": os.path.relpath(CKPT, C.ROOT).replace("\\", "/"),
        "f_emb": emb,
        "vmax": VMAX,
        "n_media": N_MEDIA,
        "bands": ["%d-%d" % b for b in BANDS],
        "device": DEV,
        "rows": [],
    }
    for f in FREQS:
        d = D.sample_batch(N_MEDIA, 50000, DEV, f_lo=None, f_hi=None,
                           vmax_lo=VMAX, vmax_hi=VMAX, f_fixed=f,
                           return_info=True)
        with torch.no_grad():
            x, psi_inc = build(C.N, d["k"], d["theta"], d["v"], DEV,
                               emb=emb, no_f=no_f)
            o = model(x)
            u = torch.complex(o[:, 0], o[:, 1])
            psi_hat = psi_inc + u
            err = (psi_hat - d["psi"]).cpu().numpy()
            ref = d["psi"].cpu().numpy()
        # shift so that mode 0 sits at index n//2 on both axes
        fe = np.fft.fftshift(np.fft.fft2(err, norm="ortho"), axes=(-2, -1))
        fr = np.fft.fftshift(np.fft.fft2(ref, norm="ortho"), axes=(-2, -1))
        pe = (np.abs(fe) ** 2).mean(axis=0)
        pr = (np.abs(fr) ** 2).mean(axis=0)
        te, tr = pe.sum(), pr.sum()
        rel = np.linalg.norm(err.reshape(N_MEDIA, -1), axis=1) / \
            np.linalg.norm(ref.reshape(N_MEDIA, -1), axis=1)
        row = {
            "f": f,
            "mean_rel_l2": float(rel.mean()),
            "seed_sd": float(rel.std(ddof=1)),
            "bands": [],
        }
        for name, m in zip(out["bands"], masks):
            e, q = float(pe[m].sum()), float(pr[m].sum())
            row["bands"].append({
                "band": name,
                "ref_share": q / tr,
                "err_share": e / te,
                "ratio": (e / te) / (q / tr) if q > 0 else None,
            })
        out["rows"].append(row)
        print("[moderes] f=%4.1f  mean rel L2 = %.4f" % (f, rel.mean()),
              flush=True)

    # The peak band of the ratio should sit at the injected mode index if the
    # failure were mode-local; report where it actually sits.
    for row in out["rows"]:
        best = max(row["bands"], key=lambda b: b["ratio"])
        row["peak_ratio_band"] = best["band"]
        row["peak_ratio"] = best["ratio"]

    path = os.path.join(C.RES, "mode_resolved.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("[moderes] wrote", path)


if __name__ == "__main__":
    main()
