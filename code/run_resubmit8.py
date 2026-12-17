# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""R3.M6: extend the decisive ladders from 3 or 6 seeds to 8 training seeds.

Reviewer 3's M6 is that a three-seed exact two-sided sign-flip test has a floor of
2^-2 = 0.25, so a non-significant three-seed verdict carries no information, and
that the many such verdicts in the paper were read as "keeps the boundary in
place".  The remedy has two halves: more seeds, and an equivalence test with a
stated margin instead of a non-significant difference test.

This driver only trains the seeds that are missing.  Arms whose result.json
exists are skipped, so it is idempotent and can be restarted.  Seeds are paired
across a comparison, which is what the sign-flip test needs: rung A seed s and
rung B seed s see the same media draw.

Run:  python code/run_resubmit8.py --list
      python code/run_resubmit8.py --go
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
NEW = (6, 7)


def arms():
    G = []

    def add(name, data, extra, seed, purpose):
        G.append(dict(name=name, data=os.path.join(C.DATA, data), extra=extra,
                      seed=seed, purpose=purpose))

    for s in NEW:
        # reference arm, the denominator of every ladder comparison
        add("main_fno_a025_s%d" % s, "train_a025", FNO + EP, s,
            "M6 reference arm seed")
        # capacity ladder: width 64 and the new third rung width 96
        add("cap_w64_a025_s%d" % s, "train_a025",
            ["--model", "fno", "--width", "64", "--modes", "20", "--layers",
             "4", "--proj", "128", "--norm", "layer"] + EP, s,
            "M6 capacity width 64")
        add("cap_w96_a025_s%d" % s, "train_a025",
            ["--model", "fno", "--width", "96", "--modes", "20", "--layers",
             "4", "--proj", "128", "--norm", "layer"] + EP, s,
            "M6 capacity width 96")
        # mode ladder: the two rungs the floor claim rests on
        for m in (2, 8):
            add("mode_m%02d_s%d" % (m, s), "train_a025",
                ["--model", "fno", "--width", "40", "--modes", str(m),
                 "--layers", "4", "--proj", "128", "--norm", "layer"] + EP, s,
                "M6 mode rung")
        # data ladder
        for n in (1536, 3072, 6144):
            add("ndata_n%05d_s%d" % (n, s), "train_a025",
                FNO + EP + ["--n-train", str(n)], s, "M6 data rung")
        # bandwidth ladder
        for tag, folder in (("b2", "train_b025_2"), ("b6", "train_b025_6")):
            add("band_%s_s%d" % (tag, s), folder, FNO + EP, s, "M6 band rung")
        # the two conditioning ablations quoted in the same family
        add("nof_fno_a025_s%d" % s, "train_a025",
            FNO + EP + ["--no-f-channel"], s, "M6 no frequency channel")
        add("nonorm_fno_a025_s%d" % s, "train_a025",
            ["--model", "fno", "--width", "40", "--modes", "20", "--layers",
             "4", "--proj", "128", "--norm", "none"] + EP, s,
            "M6 no normalisation")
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
            print("%-22s seed=%d %-28s %s"
                  % (s["name"], s["seed"], s["purpose"], "DONE" if done else ""))
        print("%d arms, %d pending"
              % (len(G), sum(not os.path.exists(os.path.join(
                  C.RUNS, s["name"], "result.json")) for s in G)))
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
