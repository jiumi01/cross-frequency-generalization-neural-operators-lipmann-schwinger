# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""Training arms added for the resubmission, run strictly one at a time.

Every arm here answers one numbered reviewer comment; the mapping is in the
`purpose` field and is repeated in the response letter, so a run name can be
traced back to the sentence it supports.

  R1.5 / R3.Q1  nof      drop the scalar f/F_MAX input plane entirely: the
                         network sees v, Re psi_inc, Im psi_inc only, so the
                         frequency can enter solely through the incident field
  R1.5          nonorm   drop the per-layer normalisation (GroupNorm(1, w))
  R3.M3         tune300  300 epochs instead of 55, same recipe otherwise
  R3.M6         seeds    bring the decisive ladders from 3 to 6 training seeds

Runs whose result.json already exists are skipped, so this driver is
idempotent and can be restarted after an interruption.  It never evaluates:
evaluation shares the GPU, and the project rule is that evaluation must not run
concurrently with training (a concurrent evaluation once pushed a run past its
per-spec timeout and silently dropped a seed).

Usage:
    python code/run_resubmit.py --list
    python code/run_resubmit.py --go [--only nof]
"""
import os
import sys
import argparse
import subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

PY = sys.executable
FNO = ["--model", "fno", "--width", "40", "--modes", "20", "--layers", "4",
       "--proj", "128", "--norm", "layer"]
EP = ["--epochs", "55", "--n-train", "12288", "--batch", "64"]


def spec(name, data, extra, seed, purpose):
    return dict(name=name, data=os.path.join(C.DATA, data), extra=extra,
                seed=seed, purpose=purpose)


def arms():
    G = []
    # --- R1.5 / R3.Q1: frequency enters only through psi_inc ----------------
    for s in (0, 1, 2):
        G.append(spec("nof_fno_a025_s%d" % s, "train_a025",
                      FNO + EP + ["--no-f-channel"], s,
                      "R1.5/R3.Q1 no frequency channel"))
    # --- R1.5: no normalisation --------------------------------------------
    for s in (0, 1, 2):
        G.append(spec("nonorm_fno_a025_s%d" % s, "train_a025",
                      ["--model", "fno", "--width", "40", "--modes", "20",
                       "--layers", "4", "--proj", "128", "--norm", "none"]
                      + EP, s, "R1.5 no group normalisation"))
    # --- R3.M3: is 55 epochs undertraining? --------------------------------
    G.append(spec("tune300_a025_s0", "train_a025",
                  FNO + ["--epochs", "300", "--n-train", "12288",
                         "--batch", "64"], 0, "R3.M3 longer schedule"))
    # --- R3.M6: six training seeds on the ladders the claim rests on -------
    # --- R1.4a: third capacity rung, width 96 ------------------------------
    for s in (0, 1, 2):
        G.append(spec("cap_w96_a025_s%d" % s, "train_a025",
                      ["--model", "fno", "--width", "96", "--modes", "20",
                       "--layers", "4", "--proj", "128", "--norm", "layer"]
                      + EP, s, "R1.4a capacity third rung"))
    for s in (2, 3, 4, 5):
        G.append(spec("cap_w64_a025_s%d" % s, "train_a025",
                      ["--model", "fno", "--width", "64", "--modes", "20",
                       "--layers", "4", "--proj", "128", "--norm", "layer"]
                      + EP, s, "R3.M6 capacity ladder seed"))
    for n in (1536, 3072, 6144):
        for s in (3, 4, 5):
            G.append(spec("ndata_n%05d_s%d" % (n, s), "train_a025",
                          FNO + EP + ["--n-train", str(n)], s,
                          "R3.M6 data ladder seed"))
    for tag, folder in (("b2", "train_b025_2"), ("b6", "train_b025_6")):
        for s in (1, 2):
            G.append(spec("band_%s_s%d" % (tag, s), folder, FNO + EP, s,
                          "R3.M6 band ladder seed"))
    for m in (2, 8):
        for s in (1, 2):
            G.append(spec("mode_m%02d_s%d" % (m, s), "train_a025",
                          ["--model", "fno", "--width", "40", "--modes",
                           str(m), "--layers", "4", "--proj", "128",
                           "--norm", "layer"] + EP, s,
                          "R3.M6 mode ladder seed"))
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    G = arms()
    if a.list:
        for s in G:
            done = os.path.exists(os.path.join(C.RUNS, s["name"], "result.json"))
            print("%-22s %-12s seed=%d %-38s %s"
                  % (s["name"], os.path.basename(s["data"]), s["seed"],
                     s["purpose"], "DONE" if done else ""))
        print("%d arms, %d pending"
              % (len(G), sum(not os.path.exists(os.path.join(C.RUNS, s["name"],
                                                             "result.json"))
                             for s in G)))
        return
    if not a.go:
        ap.error("use --list or --go")
    for s in G:
        if a.only and a.only not in s["name"]:
            continue
        out = os.path.join(C.RUNS, s["name"])
        if os.path.exists(os.path.join(out, "result.json")):
            print("[skip] %s" % s["name"], flush=True)
            continue
        cmd = [PY, os.path.join(C.ROOT, "code", "train.py"),
               "--name", s["name"], "--data", s["data"],
               "--seed", str(s["seed"])] + s["extra"]
        print("[run ] %s  (%s)" % (s["name"], s["purpose"]), flush=True)
        r = subprocess.run(cmd, cwd=C.ROOT)
        if r.returncode != 0:
            print("[FAIL] %s returncode=%d" % (s["name"], r.returncode),
                  flush=True)
    print("[done] all arms", flush=True)


if __name__ == "__main__":
    main()
