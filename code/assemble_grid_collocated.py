# -*- coding: utf-8 -*-
"""Assemble results/grid_conv_collocated.json in the schema that
make_results_tex.py already reads, so the macros and the table regenerate from
the pipeline instead of being hand-edited.

Stage A rows come from resubmit_gridcheck_generic_{v025,v100}.json (the
collocated 'point|stride|psi' cell); stage B rows from resubmit_stageb.json.
The block column stays available in both source files for the response letter.
"""
import json
import io
import os

RES = r"D:\workbudd成果\神经算子求解 Lippmann–Schwinger 积分方程的跨频率泛化研究\results"


def load(name):
    return json.load(io.open(os.path.join(RES, name), encoding="utf-8"))


g = load("resubmit_gridcheck_generic_v025.json")
gs = load("resubmit_gridcheck_generic_v100.json")
b = load("resubmit_stageb.json")
old = load("grid_conv_three.json")

out = {"stage": "three-grid-collocated", "freqs": g["freqs"], "gamma": g["gamma"],
       "corr": g["corr"], "device": g.get("device", "cuda")}

# ---- stage A: collocated reference convergence -----------------------------
for key, src in (("ref_0.25", g), ("ref_1.00", gs)):
    rows = []
    for r in src["rows"]:
        c = r["cells"]["point|stride|psi"]
        rows.append(dict(f=r["f"], d64v128=c["d64v128"], d128v256=c["d128v256"],
                         d64v256=c["d64v256"], p=c["p"],
                         triv64=None, triv128=None, triv256=None))
    out[key] = dict(vmax=src["vmax"], n=src["n"], seed=src["seed"], rows=rows)

# ---- stage B: model scored against collocated targets ----------------------
for key, tag in (("model_0.25", "0.25"), ("model_1.00", "1.00")):
    s = b[tag]
    rows = []
    for r in s["rows"]:
        st = r["stride"]
        rows.append(dict(f=r["f"], e64=st["e64"], e128=st["e128"], e256=st["e256"],
                         b64=st["b64"], b128=st["b128"], b256=st["b256"],
                         e_native=r.get("e_native")))
    out[key] = dict(vmax=s["vmax"], n=s["n"], seed=s["seed"], rows=rows)
    out[key]["sum"] = dict(stride=s["sum_stride"], block=s["sum_block"])

out["total_s"] = 0.0
with io.open(os.path.join(RES, "grid_conv_collocated.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("wrote results/grid_conv_collocated.json")
for key in ("ref_0.25", "ref_1.00", "model_0.25", "model_1.00"):
    print(key, "n=", out[key]["n"], "rows=", len(out[key]["rows"]))
print("old model_0.25 e64 first/last:",
      old["model_0.25"]["rows"][0]["e64"], old["model_0.25"]["rows"][-1]["e64"])
