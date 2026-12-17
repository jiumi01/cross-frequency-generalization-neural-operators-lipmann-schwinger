# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""MscaleFNO port at the extended budget (300 epochs, seeds 0-2), review round 10.

Question answered
-----------------
Under a training protocol matched to the reference FNO in epochs and data
exposure (same data, band [1, 4], v_max = 0.25, 12288 training media, the same
200 paired test media, same optimizer and cosine schedule, no weight decay),
does a reduced-parameter port of the multi-scale FNO (MscaleFNO: eight parallel
FNO branches with trainable input scales and branch weights) remove the
cross-frequency boundary?

Protocol
--------
  main comparison       55 epochs, identical for every arm (already reported)
  extended budget       MscaleFNO 300 epochs, checkpoint selected by validation
                        (best val), the selection rule stated explicitly
  matched budget        the reference FNO at 300 epochs (runs/tune300_a025_s*),
                        three seeds, otherwise identical to the 55-epoch arm

Statistical unit (round 10)
---------------------------
The two arms share the seed index (seed 0, 1, 2), the 200 test media and the
evaluation pipeline, so the paired difference is evaluated seed by seed and
over seeds:

  per seed              per-medium difference d_s(m) = metric_arm_s(m) -
                        metric_ref_s(m) for m = 1..200; 95% CI by a media-level
                        percentile bootstrap that resamples the 200 paired
                        media with a common index (2000 resamples)
  across seeds          mean over the three seeds; +/- is one standard
                        deviation across the three seed-level differences
                        (n = 3, ddof = 1), NOT a standard error; 95% CI by a
                        two-level percentile bootstrap (2000 resamples): the
                        inner level resamples the 200 paired media with a
                        common index, the outer level resamples the three seed
                        pairs (the same seed index in both arms, because the
                        seed pairing is the unit of the comparison).  With
                        three training seeds this interval is approximate.

The previous version of this script resampled the two arms' seed indices
independently at the outer level, which throws away the same-seed pairing and
returns a wider interval.  That is not the paired statistic the text quotes,
so it was replaced rather than relabelled.

Reported per seed and across seeds
----------------------------------
  in-band error      mean over f <= 4
  r1                 eps(5) / eps(4)
  plateau            mean over f >= 6
  edge               eps(4)
  locators           f* (first node > 6x the band-edge node), onset (50% of
                     own plateau), step (adjacent-node interval of largest
                     rise), from code/locators.py; DISCRETE, so reported per
                     seed and as a frequency table, not as mean +/- SD
  training state     best epoch, best val, final train / val
  paired difference  Mscale - FNO(55 ep), Mscale - FNO(300 ep) and
                     FNO(300 ep) - FNO(55 ep), in-band and plateau
  wall clock         archived result.json `sec` for the 300-epoch arms

Usage
-----
    python code/analyze_mscale.py            # prints, writes verdict json and
                                             # regenerates gen_mscale.tex,
                                             # gen_tab_mscale.tex and
                                             # gen_tab_mscale_paired.tex
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import locators as L

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
PILOT = os.environ.get("MSCALE_PILOT", os.path.join(RES, "mscale_pilot"))
VMAX = "0.25"
VMAX_I = 2          # v_max axis order in percell: 0.05, 0.10, 0.25, 0.50, 1.00
SEEDS = (0, 1, 2)
F_EDGE, F_IN, F_ONE, F_PLAT = 4.0, 4.0, 5.0, 6.0
NBOOT = 2000
RNG_SEED = 12345


def load_eval(path):
    d = json.load(open(path, encoding="utf-8"))
    rows = d["sweep"][VMAX]
    f = np.array([r["f"] for r in rows], float)
    e = np.array([r["mean"] for r in rows], float)
    return f, e, d


def percell_arrays(name, directory):
    path = os.path.join(directory, "percell_%s.npz" % name)
    z = np.load(path)
    return z["per"], z["per_ib"], z["f_test"], z["vmax"]


def train_state(logpath):
    """best epoch (first epoch achieving the final best val), final train/val."""
    pat = re.compile(r"ep\s+(\d+)\s+train=([0-9.eE+-]+)\s+val=([0-9.eE+-]+)\s+best=([0-9.eE+-]+)")
    if not os.path.exists(logpath):
        return None
    rows = []
    for line in open(logpath, encoding="utf-8"):
        m = pat.search(line)
        if m:
            rows.append((int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))))
    if not rows:
        return None
    best_val = min(r[3] for r in rows)
    best_ep = min(r[0] for r in rows if abs(r[3] - best_val) <= 1e-12)
    last = rows[-1]
    return dict(epochs=last[0], best_epoch=best_ep, best_val=best_val,
                final_train=last[1], final_val=last[2])


def one_seed(seed):
    path = os.path.join(PILOT, "eval_mscale_a025_s%d_e300.json" % seed)
    if not os.path.exists(path):
        return None
    f, e, d = load_eval(path)
    by = {round(float(x), 4): float(y) for x, y in zip(f, e)}
    st = train_state(os.path.join(ROOT, "runs", "mscale_a025_s%d_e300" % seed, "train.log")) or {}
    # train.log prints every tenth epoch, so the epoch at which the best val was
    # reached is taken from the checkpoint record in the evaluation json; the
    # log supplies the final train/val and the printed best value.
    best_val = d.get("ckpt_val", st.get("best_val"))
    return dict(seed=seed, f=f, e=e, n=int(d["n"]), ckpt_epoch=d.get("ckpt_epoch"),
                ckpt_val=best_val, params=d.get("params"),
                inband=float(e[f <= F_IN + 1e-9].mean()),
                edge=by[F_EDGE], f5=by[F_ONE], r1=by[F_ONE] / by[F_EDGE],
                plateau=float(e[f >= F_PLAT - 1e-9].mean()),
                fstar=L.loc_fstar(f, e, F_EDGE),
                onset=L.loc_onset(f, e, F_EDGE),
                step=L.loc_step(f, e, F_EDGE),
                state=dict(st, best_epoch=d.get("ckpt_epoch"), best_val=best_val))


def curve_stats(per, f):
    """Descriptors from one arm's (n_freq, n_media) error array."""
    e = per.mean(axis=1)
    by = {round(float(x), 4): float(y) for x, y in zip(f, e)}
    return dict(inband=float(e[f <= F_IN + 1e-9].mean()),
                r1=by[F_ONE] / by[F_EDGE], f5=by[F_ONE],
                plateau=float(e[f >= F_PLAT - 1e-9].mean()),
                edge=by[F_EDGE],
                fstar=L.loc_fstar(f, e, F_EDGE),
                onset=L.loc_onset(f, e, F_EDGE),
                step=L.loc_step(f, e, F_EDGE))


def arm_percell(arm):
    """Per-media error on the v_max = 0.25 grid, shape (n_freq, 200) per seed."""
    out = {}
    for i in SEEDS:
        if arm == "mscale":
            pm, _, fm, _ = percell_arrays("mscale_a025_s%d_e300" % i, PILOT)
        else:
            pm, _, fm, _ = percell_arrays("%s_a025_s%d" % (arm, i), RES)
        out[i] = (pm[VMAX_I].astype(np.float64), fm)
    return out


def two_level_bootstrap(diff, rng):
    """Seed-paired two-level percentile bootstrap over seed x media.

    diff : (n_seeds, n_media) per-media paired differences (arm - reference),
    with row s the difference for the paired seeds s.

    Inner level: resample the 200 paired media with one common index.
    Outer level: resample the three seed pairs with one common index, i.e. the
    same seed is drawn for both arms because the comparison is seed-paired.
    """
    ns, nm = diff.shape
    idx_s = rng.integers(0, ns, size=(NBOOT, ns))
    idx_m = rng.integers(0, nm, size=(NBOOT, nm))
    d_seed = diff[idx_s].mean(axis=1)                       # (NBOOT, nm)
    boot = d_seed[np.arange(NBOOT)[:, None], idx_m].mean(axis=1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def paired_stats(arm_pc, ref_pc, sel):
    """Paired per-medium difference of one scalar, per seed and across seeds."""
    diffs, per_seed = [], []
    for i in SEEDS:
        pa, fa = arm_pc[i]
        pb, _ = ref_pc[i]
        diff = pa[sel(fa)].mean(axis=0) - pb[sel(fa)].mean(axis=0)
        diffs.append(diff)
        rng = np.random.default_rng(RNG_SEED)
        idx = rng.integers(0, diff.size, size=(NBOOT, diff.size))
        bs = diff[idx].mean(axis=1)
        per_seed.append(dict(seed=i, diff=float(diff.mean()),
                             lo=float(np.percentile(bs, 2.5)),
                             hi=float(np.percentile(bs, 97.5))))
    d = np.stack(diffs)                       # (3, 200)
    seed_means = d.mean(axis=1)
    lo, hi = two_level_bootstrap(d, np.random.default_rng(RNG_SEED))
    return dict(per_seed=per_seed, mean=float(seed_means.mean()),
                sd=float(seed_means.std(ddof=1)), ci=[lo, hi])


def _ff(x, d):
    return ("%." + str(d) + "f") % x


def _sf(x, d):
    """Signed number for math-mode table cells."""
    s = _ff(x, d)
    return ("+" + s) if x > 0 else s


def write_tex(verdict, fno, fno3, trivial):
    """Main-text macros and the SI tables (into paper/en, then synced)."""
    from collections import Counter
    seeds = verdict["seeds"]
    me, sd = verdict["seed_mean"], verdict["seed_sd"]
    steps = [tuple(s["step"]) for s in seeds]
    step_lo, step_hi = min(x[0] for x in steps), max(x[1] for x in steps)
    n = len(seeds)
    fc = Counter(s["fstar"] for s in seeds)
    oc = Counter(s["onset"] for s in seeds)
    fs_top = sorted(fc.items(), key=lambda kv: (-kv[1], kv[0]))
    on_top = sorted(oc.items(), key=lambda kv: (-kv[1], kv[0]))
    n_major = fs_top[0][1]
    params = seeds[0]["params"] / 1e6
    fno_params = fno["params"] / 1e6
    train_final = max(s["state"]["final_train"] for s in seeds)
    ck = [s["ckpt_epoch"] for s in seeds]
    pi = verdict["paired"]            # Mscale - FNO(55 ep)
    p3 = verdict["paired_fno300"]     # Mscale - FNO(300 ep)
    pb = verdict["paired_budget"]     # FNO(300 ep) - FNO(55 ep)
    wall = verdict["wall"]
    M = []
    A = M.append
    A("% Auto-generated by code/analyze_mscale.py -- do not edit.")
    for name, val in [
        ("MsfIn", _ff(me["inband"], 3)), ("MsfInSd", _ff(sd["inband"], 3)),
        ("MsfRone", _ff(me["r1"], 2)), ("MsfRoneSd", _ff(sd["r1"], 2)),
        ("MsfPlat", _ff(me["plateau"], 3)), ("MsfPlatSd", _ff(sd["plateau"], 3)),
        ("MsfEdge", _ff(me["edge"], 3)), ("MsfEdgeSd", _ff(sd["edge"], 3)),
        ("MsfStepLo", _ff(step_lo, 2)), ("MsfStepHi", _ff(step_hi, 2)),
        ("MsfFnoIn", _ff(fno["mean"]["inband"], 3)),
        ("MsfFnoInSd", _ff(fno["sd"]["inband"], 3)),
        ("MsfFnoInFour", _ff(fno["mean"]["inband"], 4)),
        ("MsfFnoThreeInFour", _ff(fno3["mean"]["inband"], 4)),
        ("MsfFnoRone", _ff(fno["mean"]["r1"], 2)),
        ("MsfFone", _ff(me["f5"], 3)), ("MsfFnoFone", _ff(fno["mean"]["f5"], 3)),
        ("MsfFnoPlat", _ff(fno["mean"]["plateau"], 3)),
        ("MsfFnoPlatSd", _ff(fno["sd"]["plateau"], 3)),
        ("MsfFnoEdge", _ff(fno["mean"]["edge"], 3)),
        ("MsfFnoStepLo", _ff(fno["loc"]["step"][0], 2)),
        ("MsfFnoStepHi", _ff(fno["loc"]["step"][1], 2)),
        ("MsfFnoFstar", "%g" % fno["loc"]["fstar"]),
        ("MsfFnoOnset", "%g" % fno["loc"]["onset"]),
        # 300-epoch reference FNO on the same seeds (matched budget)
        ("MsfFnoThreeIn", _ff(fno3["mean"]["inband"], 3)),
        ("MsfFnoThreeInSd", _ff(fno3["sd"]["inband"], 3)),
        ("MsfFnoThreePlat", _ff(fno3["mean"]["plateau"], 3)),
        ("MsfFnoThreePlatSd", _ff(fno3["sd"]["plateau"], 3)),
        ("MsfFnoThreeEdge", _ff(fno3["mean"]["edge"], 3)),
        ("MsfFnoThreeRone", _ff(fno3["mean"]["r1"], 2)),
        ("MsfFnoThreeStepLo", _ff(fno3["loc"]["step"][0], 2)),
        ("MsfFnoThreeStepHi", _ff(fno3["loc"]["step"][1], 2)),
        ("MsfFnoThreeFstar", "%g" % fno3["loc"]["fstar"]),
        ("MsfFnoThreeOnset", "%g" % fno3["loc"]["onset"]),
        # paired difference, Mscale - FNO(55 ep), seed-paired two-level CI
        ("MsfInDiff", _ff(pi["inband"]["mean"], 4)),
        ("MsfInCiLo", _ff(pi["inband"]["ci"][0], 4)),
        ("MsfInCiHi", _ff(pi["inband"]["ci"][1], 4)),
        ("MsfPlatDiff", _ff(pi["plateau"]["mean"], 4)),
        ("MsfPlatCiLo", _ff(pi["plateau"]["ci"][0], 4)),
        ("MsfPlatCiHi", _ff(pi["plateau"]["ci"][1], 4)),
        # paired difference, Mscale - FNO(300 ep)
        ("MsfInDiffThree", _ff(p3["inband"]["mean"], 4)),
        ("MsfInCiThreeLo", _ff(p3["inband"]["ci"][0], 4)),
        ("MsfInCiThreeHi", _ff(p3["inband"]["ci"][1], 4)),
        ("MsfPlatDiffThree", _ff(p3["plateau"]["mean"], 4)),
        ("MsfPlatCiThreeLo", _ff(p3["plateau"]["ci"][0], 4)),
        ("MsfPlatCiThreeHi", _ff(p3["plateau"]["ci"][1], 4)),
        # paired difference, FNO(300 ep) - FNO(55 ep): the budget effect
        ("MsfBudgetInDiff", _ff(pb["inband"]["mean"], 4)),
        ("MsfBudgetInCiLo", _ff(pb["inband"]["ci"][0], 4)),
        ("MsfBudgetInCiHi", _ff(pb["inband"]["ci"][1], 4)),
        ("MsfBudgetPlatDiff", _ff(pb["plateau"]["mean"], 4)),
        ("MsfBudgetPlatCiLo", _ff(pb["plateau"]["ci"][0], 4)),
        ("MsfBudgetPlatCiHi", _ff(pb["plateau"]["ci"][1], 4)),
        # archived wall clock, minutes per 300-epoch seed (shared GPU)
        ("MsfWallLo", "%d" % round(wall["mscale_min"])),
        ("MsfWallHi", "%d" % round(wall["mscale_max"])),
        ("MsfFnoThreeWallLo", "%d" % round(wall["fno300_min"])),
        ("MsfFnoThreeWallHi", "%d" % round(wall["fno300_max"])),
        ("MsfPlatRatio", _ff(me["plateau"] / trivial, 2)),
        ("MsfFnoPlatRatio", _ff(fno["mean"]["plateau"] / trivial, 2)),
        ("MsfTrivial", _ff(trivial, 3)),
        ("MsfParams", _ff(params, 2)), ("MsfFnoParams", _ff(fno_params, 2)),
        ("MsfEpochs", "%d" % max(s["state"]["epochs"] for s in seeds)),
        ("MsfCkptLo", "%d" % min(ck)), ("MsfCkptHi", "%d" % max(ck)),
        ("MsfTrainFinal", _ff(train_final, 3)),
        ("MsfPilotIn", _ff(verdict["pilot"]["mscale_s0_inband"], 3)),
        ("MsfFnoSeedZeroIn", _ff(verdict["pilot"]["fno_s0_inband"], 3)),
        ("MsfOnsetMajor", "%g" % on_top[0][0]),
        ("MsfOnsetMinor", "%g" % on_top[1][0]),
        ("MsfFstarMajor", "%g" % fs_top[0][0]),
        ("MsfFstarMinor", "%g" % fs_top[1][0]),
        ("MsfMajorCount", "%d" % n_major), ("MsfSeedN", "%d" % n),
    ]:
        A("\\newcommand{\\%s}{%s}" % (name, val))
    out = os.path.join(ROOT, "paper", "en", "gen_mscale.tex")
    open(out, "w", encoding="utf-8", newline="\n").write("\n".join(M) + "\n")

    rows = []
    for s in seeds:
        rows.append("%s & %d & $%s$ & $%s$ & $%s$ & $%s$ & $%s$--$%s$ & $%g$ / $%g$ \\\\"
                    % ("MscaleFNO", s["seed"], _ff(s["inband"], 3), _ff(s["r1"], 2),
                       _ff(s["plateau"], 3), _ff(s["edge"], 3),
                       _ff(s["step"][0], 2), _ff(s["step"][1], 2), s["fstar"], s["onset"]))
    rows.append("MscaleFNO & mean & $%s\\pm %s$ & $%s\\pm %s$ & $%s\\pm %s$ & $%s\\pm %s$ & $%s$--$%s$ & --- \\\\"
                % (_ff(me["inband"], 3), _ff(sd["inband"], 3), _ff(me["r1"], 2), _ff(sd["r1"], 2),
                   _ff(me["plateau"], 3), _ff(sd["plateau"], 3), _ff(me["edge"], 3), _ff(sd["edge"], 3),
                   _ff(step_lo, 2), _ff(step_hi, 2)))
    rows.append("\\midrule")
    rows.append("FNO & 0--2 & $%s\\pm %s$ & $%s\\pm %s$ & $%s\\pm %s$ & $%s\\pm %s$ & $%s$--$%s$ & $%g$ / $%g$ \\\\"
                % (_ff(fno["mean"]["inband"], 3), _ff(fno["sd"]["inband"], 3),
                   _ff(fno["mean"]["r1"], 2), _ff(fno["sd"]["r1"], 2),
                   _ff(fno["mean"]["plateau"], 3), _ff(fno["sd"]["plateau"], 3),
                   _ff(fno["mean"]["edge"], 3), _ff(fno["sd"]["edge"], 3),
                   _ff(fno["loc"]["step"][0], 2), _ff(fno["loc"]["step"][1], 2),
                   fno["loc"]["fstar"], fno["loc"]["onset"]))
    tab = ["\\begin{tabular}{lccccccc}", "\\toprule",
           "arm & seed & $\\varepsilon_{\\mathrm{in}}$ & $r_1$ & plateau & $\\varepsilon_{4}$ & largest step & $f^{\\star}$ / onset \\\\",
           "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"]
    out2 = os.path.join(ROOT, "paper", "en", "gen_tab_mscale.tex")
    open(out2, "w", encoding="utf-8", newline="\n").write("\n".join(tab) + "\n")

    # paired-difference table: seed-paired two-level 95% intervals
    def prow(label, block):
        seeds_txt = " / ".join("%s" % _sf([p["diff"] for p in block["inband"]["per_seed"]][k], 4)
                               for k in range(len(SEEDS)))
        return ("%s & $%s$ [$%s$, $%s$] & $%s$ [$%s$, $%s$] & $%s$ \\\\"
                % (label,
                   _sf(block["inband"]["mean"], 4), _sf(block["inband"]["ci"][0], 4),
                   _sf(block["inband"]["ci"][1], 4),
                   _sf(block["plateau"]["mean"], 4), _sf(block["plateau"]["ci"][0], 4),
                   _sf(block["plateau"]["ci"][1], 4), seeds_txt))
    pt = ["\\begin{tabular}{lccc}", "\\toprule",
          "comparison & in-band $\\Delta$ [95\\% CI] & plateau $\\Delta$ [95\\% CI] & per-seed in-band $\\Delta$ \\\\",
          "\\midrule",
          prow("MscaleFNO $-$ FNO (55 ep)", pi),
          prow("MscaleFNO $-$ FNO (300 ep)", p3),
          prow("FNO (300 ep) $-$ FNO (55 ep)", pb),
          "\\bottomrule", "\\end{tabular}"]
    out3 = os.path.join(ROOT, "paper", "en", "gen_tab_mscale_paired.tex")
    open(out3, "w", encoding="utf-8", newline="\n").write("\n".join(pt) + "\n")
    print("wrote", out)
    print("wrote", out2)
    print("wrote", out3)


def wall_minutes(run):
    p = os.path.join(ROOT, "runs", run, "result.json")
    return json.load(open(p, encoding="utf-8"))["sec"] / 60.0


def main():
    seeds = [one_seed(s) for s in SEEDS]
    have = [s for s in seeds if s is not None]
    print("MscaleFNO 300-epoch arms present: seeds", [s["seed"] for s in have])
    if not have:
        return

    print("\nper-seed curves (v_max=0.25, n=200):")
    hdr = "seed  in-band   r1     plateau  edge   f*    onset  step          ckpt@ep val"
    print(hdr)
    for s in have:
        print("%4d  %.4f  %.2f   %.4f  %.3f  %s  %s   %-11s  %3s  %.4f"
              % (s["seed"], s["inband"], s["r1"], s["plateau"], s["edge"],
                 s["fstar"], s["onset"], str(s["step"]), s["ckpt_epoch"], s["ckpt_val"]))
    print("\ntraining state:")
    for s in have:
        st = s["state"]
        if not st.get("epochs"):
            print("  seed %d: train.log missing or unparsed; best_epoch %s best_val %.4f"
                  % (s["seed"], st.get("best_epoch"), st.get("best_val", float("nan"))))
            continue
        print("  seed %d: epoch %d, best_epoch %d, best_val %.4f, final train %.4f, final val %.4f"
              % (s["seed"], st["epochs"], st["best_epoch"], st["best_val"],
                 st["final_train"], st["final_val"]))

    if len(have) == 3:
        f = have[0]["f"]
        E = np.mean([s["e"] for s in have], axis=0)
        print("\nacross seeds (mean +/- SD, n=3, ddof=1):")
        for key in ("inband", "r1", "plateau", "edge"):
            v = np.array([s[key] for s in have])
            print("  %-8s %.4f +/- %.4f" % (key, v.mean(), v.std(ddof=1)))
        print("  locators on the seed-mean curve: f*=%s onset=%s step=%s"
              % (L.loc_fstar(f, E, F_EDGE), L.loc_onset(f, E, F_EDGE), L.loc_step(f, E, F_EDGE)))
        print("  discrete locator frequencies:")
        for key in ("fstar", "onset", "step"):
            vals = [s[key] for s in have]
            uniq = sorted(set(vals), key=lambda x: (str(type(x)), x))
            print("    %-5s %s" % (key, {str(u): vals.count(u) for u in uniq}))

        # Reference arms on the same seeds: FNO at 55 epochs (main_fno) and at
        # 300 epochs (tune300), scored on the same 200 paired media.
        pc = {k: arm_percell(k) for k in ("main_fno", "tune300", "mscale")}
        fno_rows = [curve_stats(pc["main_fno"][i][0], pc["main_fno"][i][1]) for i in SEEDS]
        fno_mean = {k: float(np.mean([r[k] for r in fno_rows]))
                    for k in ("inband", "r1", "plateau", "edge", "f5")}
        fno_sd = {k: float(np.std([r[k] for r in fno_rows], ddof=1))
                  for k in ("inband", "r1", "plateau", "edge", "f5")}
        mean_per = np.mean([pc["main_fno"][i][0] for i in SEEDS], axis=0)
        fno_loc = curve_stats(mean_per, pc["main_fno"][0][1])
        fno_params = json.load(open(os.path.join(RES, "eval_main_fno_a025_s0.json"),
                                    encoding="utf-8")).get("params")
        triv = json.load(open(os.path.join(RES, "triv_paired.json"),
                              encoding="utf-8"))["data"][VMAX]
        tv = [x for k, v in triv.items() if k.startswith("f=") and float(k[2:]) >= F_PLAT - 1e-9
              for x in v]
        trivial = float(np.mean(tv))
        fno_summary = dict(mean=fno_mean, sd=fno_sd,
                           loc=dict(fstar=fno_loc["fstar"], onset=fno_loc["onset"],
                                    step=list(fno_loc["step"])),
                           params=fno_params)

        f3_rows = [curve_stats(pc["tune300"][i][0], pc["tune300"][i][1]) for i in SEEDS]
        f3_mean = {k: float(np.mean([r[k] for r in f3_rows]))
                   for k in ("inband", "r1", "plateau", "edge", "f5")}
        f3_sd = {k: float(np.std([r[k] for r in f3_rows], ddof=1))
                 for k in ("inband", "r1", "plateau", "edge", "f5")}
        mean_per3 = np.mean([pc["tune300"][i][0] for i in SEEDS], axis=0)
        f3_loc = curve_stats(mean_per3, pc["tune300"][0][1])
        fno3_summary = dict(mean=f3_mean, sd=f3_sd,
                            loc=dict(fstar=f3_loc["fstar"], onset=f3_loc["onset"],
                                     step=list(f3_loc["step"])),
                            params=fno_params)
        print("\nreference FNO, seeds 0-2:")
        for key in ("inband", "r1", "plateau", "edge", "f5"):
            print("  %-8s %.4f +/- %.4f" % (key, fno_mean[key], fno_sd[key]))
        print("  locators on the seed-mean curve: f*=%s onset=%s step=%s"
              % (fno_loc["fstar"], fno_loc["onset"], fno_loc["step"]))
        print("  trivial baseline plateau: %.4f" % trivial)
        print("\nreference FNO at 300 epochs (tune300), seeds 0-2:")
        for key in ("inband", "r1", "plateau", "edge", "f5"):
            print("  %-8s %.4f +/- %.4f" % (key, f3_mean[key], f3_sd[key]))
        print("  locators on the seed-mean curve: f*=%s onset=%s step=%s"
              % (f3_loc["fstar"], f3_loc["onset"], f3_loc["step"]))

        sel_in = lambda ff: ff <= F_IN + 1e-9
        sel_pl = lambda ff: ff >= F_PLAT - 1e-9
        pseg = (("inband", sel_in), ("plateau", sel_pl))
        paired, paired3, pairedb = {}, {}, {}
        print("\npaired per-medium differences (seed-paired two-level 95% CI):")
        for comp, sel in pseg:
            pi = paired_stats(pc["mscale"], pc["main_fno"], sel)
            p3 = paired_stats(pc["mscale"], pc["tune300"], sel)
            pb = paired_stats(pc["tune300"], pc["main_fno"], sel)
            paired[comp], paired3[comp], pairedb[comp] = pi, p3, pb
            for tag, blk in (("Mscale-FNO55", pi), ("Mscale-FNO300", p3),
                             ("FNO300-FNO55", pb)):
                print("  %-7s %-12s %+.4f +/- %.4f (seed SD)  95%% CI [%+.4f, %+.4f]"
                      % (comp, tag, blk["mean"], blk["sd"], blk["ci"][0], blk["ci"][1]))
            print("    per-seed Mscale-FNO55: " + " ".join(
                "%+.4f" % p["diff"] for p in pi["per_seed"]))

        def inband_of(path):
            ff, ee, _ = load_eval(path)
            return float(ee[ff <= F_IN + 1e-9].mean())

        pilot_in = inband_of(os.path.join(PILOT, "eval_mscale_a025_s0.json"))
        f0_in = inband_of(os.path.join(RES, "eval_main_fno_a025_s0.json"))
        wall = dict(
            mscale_min=min(wall_minutes("mscale_a025_s%d_e300" % i) for i in SEEDS),
            mscale_max=max(wall_minutes("mscale_a025_s%d_e300" % i) for i in SEEDS),
            fno300_min=min(wall_minutes("tune300_a025_s%d" % i) for i in SEEDS),
            fno300_max=max(wall_minutes("tune300_a025_s%d" % i) for i in SEEDS))
        print("\npilot seed 0 in-band: MscaleFNO %.4f vs FNO(55 ep) %.4f"
              % (pilot_in, f0_in))
        print("archived wall clock per 300-epoch seed (min): MscaleFNO %.0f-%.0f, "
              "FNO %.0f-%.0f" % (wall["mscale_min"], wall["mscale_max"],
                                 wall["fno300_min"], wall["fno300_max"]))

        verdict = dict(
            seeds=[dict(seed=s["seed"], inband=s["inband"], r1=s["r1"],
                        plateau=s["plateau"], edge=s["edge"], f5=s["f5"],
                        fstar=s["fstar"],
                        onset=s["onset"], step=list(s["step"]),
                        ckpt_epoch=s["ckpt_epoch"], ckpt_val=s["ckpt_val"],
                        params=s["params"], state=s["state"]) for s in have],
            seed_mean={k: float(np.mean([s[k] for s in have])) for k in ("inband", "r1", "plateau", "edge", "f5")},
            seed_sd={k: float(np.std([s[k] for s in have], ddof=1)) for k in ("inband", "r1", "plateau", "edge", "f5")},
            fno=fno_summary, fno300=fno3_summary, trivial=trivial,
            paired=paired, paired_fno300=paired3, paired_budget=pairedb,
            pilot=dict(mscale_s0_inband=pilot_in, fno_s0_inband=f0_in),
            wall=wall,
            stat_note=("per-seed and across-seed paired differences; +/- is the SD "
                       "over the three seed-level differences (n=3, ddof=1); 95% CI "
                       "is a two-level percentile bootstrap (2000 resamples) "
                       "resampling the 200 paired media within the inner level and "
                       "the three seed pairs at the outer level"))
        out = os.path.join(RES, "mscale_verdict.json")
        json.dump(verdict, open(out, "w", encoding="utf-8"), indent=1)
        print("\nwrote", out)
        write_tex(verdict, fno_summary, fno3_summary, trivial)


if __name__ == "__main__":
    main()
