# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""BA2-U: the anchored residual operator with a U-Net trunk.

BA2 (code/run_ba2.py) calibrated the deep Born head on the reference FNO trunk
and got, at v=0.25,

    head alone (M=8)       in-band 0.0151   plateau 0.0241
    head + FNO residual    in-band 0.0075   plateau 0.0252

The head itself is trunk-free: its coefficients come from an in-band
least-squares fit on the training cache and no network enters them.  What the
trunk supplies is only the learned residual r_theta of Eq. (resid).  A reviewer
question the manuscript has to answer is therefore not "does the head work on
another architecture" -- it does, by construction, because it is not a network
-- but "is the head-with-residual construction a property of the FNO trunk".

This arm swaps the trunk: the residual is the parameter-matched U-Net
(base=76, 10.87M parameters against the FNO's 10.25M) trained under the same
data, batch, learning rate, 55-epoch schedule and seeds as the BA2 FNO arm,
with the same head depth M_sel=8 and the same input channels (all eight Born
terms, as in the a025 FNO arm).

Pre-registered reading at v=0.25 (the only contrast BA2-U is run at, because
the comparison is between trunks and the a025 arms are where all four
architectures were trained):
  * PASS  : in-band <= the head alone (0.0151) AND plateau <= 1.5 x the head
            alone (0.036) -- the residual buys in-band accuracy on a second
            trunk without contaminating the plateau;
  * PARTIAL : plateau within the gate but in-band not better than the head --
            the trunk contributes nothing, so the construction is
            trunk-independent in the weak sense;
  * FAIL  : plateau > 1.5 x the head alone -- the residual contaminates out of
            band on this trunk, and the construction is FNO-specific.

Strictly serial (one training at a time), per the project's GPU discipline.
"""
import os
import sys
import json
import subprocess
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

SEEDS = (0, 1, 2)
N_TRAIN = 12288
HEAD_ORDER = 8      # M_sel at v=0.25, results/anchor_order_selection.json
HEAD_CHANNELS = None  # all eight Born terms as input, as in ba_fno_a025_m8
UNET_BASE = 76      # parameter-matched U-Net: 10.87M against the FNO's 10.25M


def sh(cmd):
    print("\n+ " + " ".join(cmd) + "\n", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd)
    print("[%.0fs] exit=%d" % (time.time() - t0, r.returncode), flush=True)
    if r.returncode != 0:
        raise SystemExit("FAILED: " + " ".join(cmd))


def verify():
    """The head depth and the trunk width are read from the archives, not
    retyped here: the depth from the in-band selection, the base width from
    the matched U-Net arm already in the manuscript."""
    sel = os.path.join(C.RES, "anchor_order_selection.json")
    if not os.path.exists(sel):
        raise SystemExit("missing %s -- run code/anchor_order_selection.py "
                         "first" % sel)
    d = json.load(open(sel))
    m = d["arms"]["0.25"]["M_sel"]
    if m != HEAD_ORDER:
        raise SystemExit("M_sel drifted at v=0.25: recorded %s, script %d"
                         % (m, HEAD_ORDER))
    cfgp = os.path.join(C.RUNS, "pmatch_unet_a025_s0", "config.json")
    if not os.path.exists(cfgp):
        raise SystemExit("missing %s -- the matched U-Net arm this run swaps in "
                         "is not archived" % cfgp)
    cfg = json.load(open(cfgp))
    if int(cfg["base"]) != UNET_BASE or int(cfg["epochs"]) != 55:
        raise SystemExit("matched U-Net protocol moved: base=%s epochs=%s"
                         % (cfg["base"], cfg["epochs"]))
    print("head depth M=%d and U-Net base=%d verified" % (m, UNET_BASE))


def train(seed):
    cmd = [PY, os.path.join(HERE, "train.py"),
           "--name", "ba_unet_a025_m%d_s%d" % (HEAD_ORDER, seed),
           "--model", "unet", "--base", str(UNET_BASE),
           "--anchor", "born", "--anchor-order", str(HEAD_ORDER)]
    if HEAD_CHANNELS is not None:
        cmd += ["--anchor-channels", str(HEAD_CHANNELS)]
    cmd += ["--data", os.path.join(C.DATA, "train_a025"),
            "--epochs", "55", "--batch", "64", "--lr", "0.001",
            "--n-train", str(N_TRAIN), "--seed", str(seed)]
    sh(cmd)


def evaluate():
    sh([PY, os.path.join(HERE, "evaluate.py"), "--all",
        "--pattern", os.path.join(C.RUNS, "ba_unet_*_m*", "checkpoint.pt")])


if __name__ == "__main__":
    if "--go" not in sys.argv:
        raise SystemExit("run_ba2_unet.py starts a GPU chain (%d runs). Pass "
                         "--go to confirm the GPU is free and this is "
                         "intentional." % len(SEEDS))
    verify()
    for s in SEEDS:
        train(s)
    evaluate()
    print("\nBA2-U chain complete.", flush=True)
