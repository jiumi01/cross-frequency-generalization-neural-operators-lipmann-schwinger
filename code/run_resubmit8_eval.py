# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""Evaluate only the shared v_max=0.25 curve needed by the M6 statistics.

The full evaluator scores five contrasts and two Born baselines.  M6 uses one
contrast and the trained-model curve only, so recomputing the other four
contrasts would multiply the remaining work without adding evidence.  Existing
full evaluation archives are reused.  Missing curves are written separately as
m6_curve_<run>.json and never replace the main evaluation archives.
"""
import os
import sys
import json

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import evaluate as E
from resubmit_stats8 import ARM_PREFIXES


def has_full_curve(name):
    p = os.path.join(C.RES, "eval_%s.json" % name)
    if not os.path.exists(p):
        return False
    try:
        d = json.load(open(p, encoding="utf-8"))
        return d.get("n") == 200 and bool(d.get("sweep", {}).get("0.25"))
    except Exception:
        return False


def main():
    names = ["%s_s%d" % (prefix, seed)
             for prefix in ARM_PREFIXES for seed in range(8)]
    for name in names:
        out = os.path.join(C.RES, "m6_curve_%s.json" % name)
        if os.path.exists(out):
            try:
                done = json.load(open(out, encoding="utf-8")).get("curve_n") == 200
            except Exception:
                done = False
            if done:
                print("[skip] %s" % name, flush=True)
                continue
        if has_full_curve(name):
            print("[skip full] %s" % name, flush=True)
            continue
        ck = os.path.join(C.RUNS, name, "checkpoint.pt")
        result = os.path.join(C.RUNS, name, "result.json")
        if not os.path.exists(ck) or not os.path.exists(result):
            print("[pending] %s" % name, flush=True)
            continue
        model, cfg = E.load_model(ck, "cuda")
        emb = cfg["cfg"].get("f_emb", "none")
        no_f = bool(cfg["cfg"].get("no_f", False))
        ib, _ = E.eval_cell(model, None, 0.25, n=200, device="cuda",
                            seed=70002, f_lo=1.0, f_hi=4.0, gamma=C.GAMMA,
                            emb=emb, no_f=no_f)
        rows = []
        for f in C.F_TEST:
            e, _ = E.eval_cell(model, f, 0.25, n=200, device="cuda",
                               seed=60002, gamma=C.GAMMA, emb=emb, no_f=no_f)
            rows.append(dict(f=f, mean=float(e.mean()), std=float(e.std()),
                             sem=float(e.std() / np.sqrt(len(e))),
                             median=float(np.median(e)),
                             q90=float(np.quantile(e, 0.9))))
        rec = dict(name=name, run=name, seed=cfg["cfg"].get("seed"),
                   n=200, gamma=C.GAMMA, f_test=C.F_TEST,
                   in_band=[dict(vmax=0.25, mean=float(ib.mean()),
                                 std=float(ib.std()))],
                   sweep={"0.25": rows}, protocol="M6 shared contrast only")
        C.save_json(rec, out)
        print("[done] %s inband=%.6f" % (name, ib.mean()), flush=True)
        del model
        import torch
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
