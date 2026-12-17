# -*- coding: utf-8 -*-
"""Per-mode spectral weight statistics for reviewer R1-5 / mechanism probe.

Hypothesis under test (reviewer's words): synthetic media are strongly
band-limited and the incident field concentrates near |n| = f; during training
on f<=4 the spectral weights attached to modes well above the band edge receive
little direct excitation, so those weights should be small after training and
the step should be a mode-indexed-weight effect.

What this script measures (CPU only, from archived checkpoints):
  For each FNO spectral layer and each retained mode index (m1,m2), the
  Frobenius norm of the complex weight W[:,:,m1,m2] over (in_ch, out_ch).
  The same statistic is computed for an *untrained* checkpoint built from the
  archived config with the same seed, giving the initialization scale.  The
  growth ratio trained/untrained is then reported by radial mode band.

  Arms: main band [1,4] (6 seeds) and the training-band ladder [1,2], [1,3],
  [1,6], [1,12] (3 seeds each).  If the hypothesis holds, high radial modes
  should stay near the initialization scale for the narrow-band arms and grow
  only once the training band reaches them.

No results are hard-coded; everything is recomputed from runs/*/checkpoint.pt.
"""
import os
import sys
import json
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
RES = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ARMS = [
    ("ref_b4", ["main_fno_a025_s%d" % s for s in range(6)], (1.0, 4.0)),
    ("band_b2", ["band_b2_s%d" % s for s in range(3)], (1.0, 2.0)),
    ("band_b3", ["band_b3_s%d" % s for s in range(3)], (1.0, 3.0)),
    ("band_b6", ["band_b6_s%d" % s for s in range(3)], (1.0, 6.0)),
    ("band_b12", ["band_b12_s%d" % s for s in range(3)], (1.0, 12.0)),
]
BANDS = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 12), (12, 20)]


def mode_norms(state, prefix="sp."):
    """Mean per-mode Frobenius norm, averaged over spectral layers and w1/w2."""
    mats = []
    for k in sorted(state):
        if not k.startswith(prefix) or ".w" not in k:
            continue
        t = state[k]
        assert t.ndim == 5 and t.shape[-1] == 2, (k, tuple(t.shape))
        c = torch.view_as_complex(t.contiguous()).detach().cpu().numpy()
        mats.append(np.sqrt(np.sum(np.abs(c) ** 2, axis=(0, 1))))
    if not mats:
        return None
    M = min(x.shape[0] for x in mats)
    return np.mean([x[:M, :M] for x in mats], axis=0)


def init_norms(cfg, seed):
    """Build the same architecture with the same seed, read its initial weights."""
    from models import FNO2d  # noqa: E402
    torch.manual_seed(seed)
    kw = dict(in_ch=4, out_ch=2, width=cfg["width"], modes=cfg["modes"],
              n_layers=cfg["layers"], proj=cfg["proj"], norm=cfg["norm"])
    m = FNO2d(**kw)
    return mode_norms(m.state_dict())


def band_summary(nrm, init):
    M = nrm.shape[0]
    ii = np.arange(M)
    r = np.sqrt(ii[:, None] ** 2 + ii[None, :] ** 2)
    out = {}
    for lo, hi in BANDS:
        mask = (r >= lo) & (r < hi)
        if not mask.any():
            continue
        key = "%d_%d" % (lo, hi)
        out[key] = dict(
            n=int(mask.sum()),
            trained=float(nrm[mask].mean()),
            init=float(init[mask].mean()),
            ratio=float(nrm[mask].mean() / init[mask].mean()),
        )
    return out


def main():
    report = dict(description="per-mode spectral weight growth, CPU-only, "
                              "recomputed from archived checkpoints",
                  bands=["%d_%d" % b for b in BANDS], arms={})
    for tag, runs, band in ARMS:
        rows = []
        stable = None
        for name in runs:
            path = os.path.join(RUNS, name, "checkpoint.pt")
            if not os.path.exists(path):
                print("[skip] missing", path)
                continue
            ck = torch.load(path, map_location="cpu", weights_only=False)
            cfg = ck["cfg"]
            seed = int(cfg.get("seed", 0))
            nrm = mode_norms(ck["model"])
            ini = init_norms(cfg, seed)
            assert nrm is not None and ini is not None
            if stable is None:
                stable = ini
            else:
                assert nrm.shape == stable.shape
            rows.append(dict(run=name, seed=seed, band=band,
                             summary=band_summary(nrm, ini)))
        if not rows:
            continue
        agg = {}
        for key in report["bands"]:
            vals = [r["summary"][key]["ratio"] for r in rows if key in r["summary"]]
            if vals:
                agg[key] = dict(n_seed=len(vals),
                                ratio_mean=float(np.mean(vals)),
                                ratio_sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                ratio_min=float(np.min(vals)),
                                ratio_max=float(np.max(vals)))
        report["arms"][tag] = dict(train_band=band, rows=rows, aggregate=agg)

    out = os.path.join(RES, "modal_weight_growth.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("[modal] wrote", out)
    for tag, d in report["arms"].items():
        a = d["aggregate"]
        print("  %-9s band=%s  " % (tag, d["train_band"]),
              " ".join("%s:%.2f±%.2f" % (k, a[k]["ratio_mean"], a[k]["ratio_sd"])
                       for k in report["bands"] if k in a))


if __name__ == "__main__":
    main()
