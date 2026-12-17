# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""R1.1(d): evaluate the contrast arms on the added non-integer frequencies.

The reviewer's concern is that the attained propagator norm is much lower at
non-integer nodes, so the in-band error statistics mix resonant and non-resonant
frequencies.  The remedy is to score the arms at f = 2 and f = 3 in band and at
f = 5.5, 6.5 and 8.5 out of band, at the same gamma and on the same media draw
as the main sweep, and to report the added nodes beside the existing ones.

The evaluation reuses the project's own per-cell routine, so the data draw, the
solver tolerance and the error definition are identical to the main sweep; only
the frequency list differs.  Results go to results/resubmit_addedfreq.json.

Run:  python code/resubmit_addedfreq.py [--names a,b] [--n 200]
"""
import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import data as D
import evaluate as E

F_ADD = [2.0, 3.0, 5.5, 6.5, 8.5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    names = a.names.split(",") if a.names else [
        "main_fno_a005_s0", "main_fno_a010_s0", "main_fno_a025_s0",
        "main_fno_a050_s0", "main_fno_a100_s0",
        "base_unet_a025_s0", "pmatch_unet_a025_s0", "base_don_a025_s0",
    ]
    out = dict(task="R1.1(d) added non-integer frequencies", f_add=F_ADD,
               n=a.n, gamma=C.GAMMA, rows=[])
    for nm in names:
        ck = os.path.join(C.RUNS, nm, "checkpoint.pt")
        if not os.path.exists(ck):
            print("[missing] %s" % nm, flush=True)
            continue
        model, cfg = E.load_model(ck, a.device)
        emb = cfg["cfg"].get("f_emb", "none")
        no_f = bool(cfg["cfg"].get("no_f", False))
        arm = cfg["cfg"].get("name", nm)
        vmax = 0.25
        for tok in nm.split("_"):
            if tok.startswith("a0") or tok.startswith("a1"):
                try:
                    vmax = int(tok[1:]) / 100.0
                except ValueError:
                    pass
        rec = dict(name=nm, vmax=vmax, cells=[])
        for f in F_ADD:
            d = D.sample_batch(a.n, 50000, a.device, vmax_lo=vmax, vmax_hi=vmax,
                               f_fixed=f, gamma=C.GAMMA)
            x, psi_inc = E.build(C.N, d["k"], d["theta"], d["v"], a.device,
                                 emb=emb, no_f=no_f)
            import torch
            with torch.no_grad():
                o = model(x)
            u = torch.complex(o[:, 0], o[:, 1])
            psi_hat = psi_inc + u
            e = (torch.linalg.norm((psi_hat - d["psi"]).reshape(a.n, -1), dim=1)
                 / torch.linalg.norm(d["psi"].reshape(a.n, -1), dim=1))
            rec["cells"].append(dict(f=f, mean=float(e.mean()),
                                     std=float(e.std())))
            print("%-22s vmax=%.2f f=%4.1f  %.4f" % (nm, vmax, f, e.mean()),
                  flush=True)
        out["rows"].append(rec)
        C.save_json(out, os.path.join(C.RES, "resubmit_addedfreq.json"))
    print("wrote results/resubmit_addedfreq.json")


if __name__ == "__main__":
    main()
