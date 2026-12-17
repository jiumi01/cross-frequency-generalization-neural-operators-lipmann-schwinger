import json, os, glob
import numpy as np
import common as C
import make_results_tex as M

ev = {}
for p in sorted(glob.glob(os.path.join(C.RES, "eval_main_fno_a025_s*.json"))):
    ev[os.path.basename(p)[5:-5]] = json.load(open(p, encoding="utf-8"))
names = M.runs_for(ev, "main_fno_a025_")
print("names", names)
print("inband()", M.inband(ev, names, 0.25))
for n in names:
    rows = ev[n]["sweep"]["0.25"]
    F = np.array([r["f"] for r in rows])
    E = np.array([r["mean"] for r in rows])
    m = F <= 4.0 + 1e-9
    print(n, "edge", M.train_edge(ev[n]), "nodes", list(F[m]),
          "mean", round(float(E[m].mean()), 5))
