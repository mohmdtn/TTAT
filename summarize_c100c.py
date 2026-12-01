"""
summarize_c100c.py - turn the per-condition shards written by eval_cifar100c.py into paper-ready tables.

    python summarize_c100c.py --dir /content/drive/MyDrive/ttat_c100c --out c100c_summary.md

Needs only numpy + pandas. Writes a markdown report (and c100c_all_results.csv) containing:
  A. coverage                                   F. controller branch usage (explainability)
  B. severity-5 table, standard 15 corruptions  G. computational cost
  C. paired comparisons (+ bootstrap tests)     H. tuned hyper-parameters
  D. severity sweep for the 5 corruption        I. "numbers for the paper": auto-generated sentences
     families studied earlier
  E. oracle / complementarity analysis

Significance: paired bootstrap over test-image indices (10,000 resamples), implemented through the
exactly equivalent multinomial formulation (resampled counts of "A right/B wrong", "A wrong/B right",
"same outcome" are multinomial), which is fast enough to test every comparison. A comparison is called
significant when the one-sided bootstrap tail probability is < 0.05 in the direction of the observed
difference (same convention as significance.py in the repository).
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

STANDARD15 = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur",
              "zoom_blur", "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate",
              "jpeg_compression"]
OUR5 = ["gaussian_noise", "gaussian_blur", "brightness", "contrast", "pixelate"]
MAIN = ["fixed_p8", "fixed_p16", "uniform_ensemble", "tent", "ttat_batch_soft", "ttat_sample_raw_soft", "ttat_sample_cal_soft"]
LABEL = {"fixed_p8": "Fixed p8", "fixed_p16": "Fixed (p16)", "fixed_p32": "Fixed p32",
         "uniform_ensemble": "Uniform Ens.", "tent": "Tent", "ttat_batch_soft": "TTAT-batch (ours)",
         "ttat_batch_hard": "TTAT-batch hard", "ttat_sample_raw_soft": "TTAT-sample (raw)",
         "ttat_sample_cal_soft": "TTAT-sample (calibrated)"}
SKIP_JSON = {"tuned_hparams.json", "cost_bench.json"}


# ----------------------------------------------------------------------------- io
def load_shards(d):
    recs, per_sample = [], {}
    for jf in sorted(glob.glob(os.path.join(d, "*.json"))):
        if os.path.basename(jf) in SKIP_JSON:
            continue
        r = json.load(open(jf))
        if "corruption" not in r:
            continue
        recs.append(r)
        nz = jf[:-5] + ".npz"
        if os.path.exists(nz):
            z = np.load(nz)
            per_sample[(r["corruption"], int(r["severity"]))] = {k: z[k] for k in z.files}
    return recs, per_sample


# ----------------------------------------------------------------------------- statistics
def paired_bootstrap(a, b, n_boot=10000, seed=0):
    """a, b: boolean correctness arrays over the same images. Returns (diff, ci_lo, ci_hi, p_not_better)."""
    d = a.astype(np.int8) - b.astype(np.int8)
    n = d.size
    p_pos, p_neg = (d == 1).sum() / n, (d == -1).sum() / n
    rng = np.random.default_rng(seed)
    cnt = rng.multinomial(n, [p_pos, p_neg, max(0.0, 1 - p_pos - p_neg)], size=n_boot)
    diffs = (cnt[:, 0] - cnt[:, 1]) / n
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), float((diffs <= 0).mean())


def verdict(diff, p_nb, alpha=0.05):
    if diff > 0 and p_nb < alpha:
        return "better"
    if diff < 0 and (1 - p_nb) < alpha:
        return "worse"
    return "ns"


def compare(per_sample, conds, a, b):
    rows = []
    for c in conds:
        ps = per_sample.get(c)
        if ps is None or a not in ps or b not in ps:
            continue
        d, lo, hi, p = paired_bootstrap(ps[a], ps[b])
        rows.append({"cond": c, "diff": d * 100, "lo": lo * 100, "hi": hi * 100, "verdict": verdict(d, p)})
    return rows


def summarize_cmp(rows):
    if not rows:
        return None
    diffs = np.array([r["diff"] for r in rows])
    return {"n": len(rows), "mean": float(diffs.mean()), "wins": int((diffs > 1e-9).sum()),
            "ties": int((np.abs(diffs) <= 1e-9).sum()), "losses": int((diffs < -1e-9).sum()),
            "sig_better": sum(r["verdict"] == "better" for r in rows),
            "sig_worse": sum(r["verdict"] == "worse" for r in rows)}


# ----------------------------------------------------------------------------- markdown helpers
def md_table(header, rows, align=None):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def f2(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default=None, help="markdown report (default: <dir>/c100c_summary.md)")
    args = ap.parse_args()
    recs, per_sample = load_shards(args.dir)
    if not recs:
        raise SystemExit(f"No result shards found in {args.dir}")
    out_md = args.out or os.path.join(args.dir, "c100c_summary.md")

    acc = {(r["corruption"], int(r["severity"])): {k: v * 100 for k, v in r["acc"].items()} for r in recs}
    rec_by = {(r["corruption"], int(r["severity"])): r for r in recs}
    long = [{"corruption": c, "severity": s, "method": m, "accuracy": v}
            for (c, s), d in acc.items() for m, v in d.items()]
    pd.DataFrame(long).to_csv(os.path.join(args.dir, "c100c_all_results.csv"), index=False)
    L = []

    # ---- A coverage
    sevs = sorted({s for _, s in acc})
    L.append("# CIFAR-100-C results summary\n")
    L.append(f"**A. Coverage.** {len(acc)} conditions, {len({c for c, _ in acc})} corruptions, severities {sevs}; "
             f"n = {sorted({r['n'] for r in recs})} images per condition.\n")
    if any(r["n"] != 10000 for r in recs):
        L.append("> **WARNING:** some shards use fewer than 10,000 images (smoke test?). Do not report these numbers.\n")

    # ---- B severity 5, standard 15
    std5 = [(c, 5) for c in STANDARD15 if (c, 5) in acc]
    if std5:
        rows = [[c.replace("_", " ")] + [f2(acc[(c, 5)].get(m)) for m in MAIN] for c, _ in std5]
        means = [f2(np.mean([acc[k][m] for k in std5 if m in acc[k]])) if any(m in acc[k] for k in std5) else "n/a" for m in MAIN]
        rows.append(["**Mean**"] + [f"**{x}**" for x in means])
        L.append(f"## B. Severity 5, standard corruptions ({len(std5)}/15 available)\n")
        L.append(md_table(["Corruption"] + [LABEL[m] for m in MAIN], rows) + "\n")

    # ---- C paired comparisons
    L.append("## C. Paired comparisons of TTAT-batch (one-sided paired bootstrap, 10,000 resamples)\n")
    sets = [("standard-15 @ severity 5", std5), ("all evaluated conditions", sorted(acc))]
    pairs = [("ttat_batch_soft", "fixed_p16"), ("ttat_batch_soft", "fixed_p8"), ("ttat_batch_soft", "tent"), ("ttat_batch_soft", "uniform_ensemble"),
             ("ttat_batch_soft", "ttat_sample_raw_soft"), ("ttat_batch_soft", "ttat_sample_cal_soft"),
             ("ttat_sample_cal_soft", "ttat_sample_raw_soft"), ("ttat_batch_soft", "ttat_batch_hard")]
    cmp_store = {}
    for sname, conds in sets:
        if not conds:
            continue
        rows = []
        for a, b in pairs:
            s = summarize_cmp(compare(per_sample, conds, a, b))
            if s is None:
                continue
            cmp_store[(sname, a, b)] = s
            rows.append([f"{LABEL[a]} vs {LABEL[b]}", s["n"], f"{s['mean']:+.2f}", f"{s['wins']}/{s['ties']}/{s['losses']}",
                         s["sig_better"], s["sig_worse"]])
        L.append(f"**{sname}** ({len(conds)} conditions)\n")
        L.append(md_table(["Comparison (A vs B)", "n", "mean A-B (pp)", "A better / tie / worse", "significantly better", "significantly worse"], rows) + "\n")

    # ---- D severity sweep
    sweep = [(c, s) for c in OUR5 for s in range(1, 6) if (c, s) in acc]
    if sweep:
        L.append("## D. Severity sweep for the five corruption families studied earlier\n")
        rows = [[f"{c.replace('_', ' ')} s{s}"] + [f2(acc[(c, s)].get(m)) for m in MAIN] for c, s in sweep]
        L.append(md_table(["Condition"] + [LABEL[m] for m in MAIN], rows) + "\n")
        rows = []
        for s in range(1, 6):
            ks = [(c, s) for c in OUR5 if (c, s) in acc]
            if ks:
                rows.append([f"severity {s} (mean of {len(ks)})"] + [f2(np.mean([acc[k][m] for k in ks if m in acc[k]])) for m in MAIN])
        L.append(md_table(["Mean over corruptions"] + [LABEL[m] for m in MAIN], rows) + "\n")

    # ---- E oracle
    L.append("## E. Oracle / complementarity across granularities\n")
    rows, gains, flips = [], [], []
    for k in sorted(acc):
        a = acc[k]
        if not all(f"fixed_p{p}" in a for p in (8, 16, 32)):
            continue
        best = max(a["fixed_p8"], a["fixed_p16"], a["fixed_p32"])
        orc = rec_by[k]["oracle_acc"] * 100
        flip = best > a["fixed_p8"] + 1e-9
        gains.append(orc - best); flips.append(flip)
        rows.append([f"{k[0].replace('_', ' ')} s{k[1]}", f2(a["fixed_p8"]), f2(a["fixed_p16"]), f2(a["fixed_p32"]),
                     f2(orc), f"+{orc - best:.2f}", "**yes**" if flip else "no"])
    if rows:
        L.append(md_table(["Condition", "patch 8", "patch 16", "patch 32", "Oracle", "Oracle gain (pp)", "Best branch != p8"], rows) + "\n")
        L.append(f"Mean oracle gain: **{np.mean(gains):.2f} pp** over {len(gains)} conditions; best single branch is not patch 8 in **{int(sum(flips))}/{len(flips)}** conditions.\n")

    # ---- F branch usage
    rows, w32_minus_w8, acc32_minus_acc8 = [], [], []
    for k in sorted(acc):
        w = rec_by[k].get("mean_weights", {}).get("ttat_batch_soft")
        a = acc[k]
        if not w or "fixed_p8" not in a:
            continue
        bestp = max((8, 16, 32), key=lambda p: a[f"fixed_p{p}"])
        rows.append([f"{k[0].replace('_', ' ')} s{k[1]}", f"{w['8']:.3f}", f"{w['16']:.3f}", f"{w['32']:.3f}", f"p{bestp}"])
        w32_minus_w8.append(w["32"] - w["8"]); acc32_minus_acc8.append(a["fixed_p32"] - a["fixed_p8"])
    if rows:
        L.append("## F. What the batch controller does: mean branch weights\n")
        L.append(md_table(["Condition", "w(p8)", "w(p16)", "w(p32)", "most accurate branch"], rows) + "\n")
        if len(rows) >= 4:
            r = pd.Series(w32_minus_w8).corr(pd.Series(acc32_minus_acc8), method="spearman")
            L.append(f"Spearman correlation across conditions between [w(p32) - w(p8)] and [acc(p32) - acc(p8)]: **{r:.2f}** "
                     f"(positive = the controller shifts weight toward the coarse branch when the coarse branch is relatively better).\n")

    # ---- E2 by severity / family / winners / do-no-harm
    FAM = {"noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
           "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "gaussian_blur"],
           "weather": ["snow", "frost", "fog"],
           "digital": ["brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]}
    cols = ["fixed_p8", "fixed_p16", "uniform_ensemble", "tent", "ttat_batch_soft"]
    L.append("## E2. Breakdowns\n")
    rows = []
    for sv in sevs:
        ks = [k for k in acc if k[1] == sv]
        rows.append([f"severity {sv} ({len(ks)} cond.)"] + [f2(np.mean([acc[k][m] for k in ks if m in acc[k]])) for m in cols])
    L.append(md_table(["Mean over corruptions"] + [LABEL[m] for m in cols], rows) + "\n")
    rows = []
    for fam, cs in FAM.items():
        ks = [k for k in acc if k[0] in cs]
        if ks:
            rows.append([f"{fam} ({len(ks)} cond.)"] + [f2(np.mean([acc[k][m] for k in ks if m in acc[k]])) for m in cols])
    L.append(md_table(["Mean over severities"] + [LABEL[m] for m in cols], rows) + "\n")
    cnt = pd.Series([max(cols, key=lambda m: acc[k][m]) for k in acc if all(m in acc[k] for m in cols)]).value_counts()
    L.append("Outright winner per condition among " + ", ".join(LABEL[m] for m in cols) + ": " +
             ", ".join(f"**{LABEL[m]}** {int(n)}" for m, n in cnt.items()) + f" (of {int(cnt.sum())}).\n")
    rows = []
    for ref in ["fixed_p16", "fixed_p8", "best_branch"]:
        for m in ["uniform_ensemble", "tent", "ttat_batch_soft"]:
            refv = (lambda k: max(acc[k][f"fixed_p{p}"] for p in (8, 16, 32))) if ref == "best_branch" else (lambda k, r=ref: acc[k][r])
            dlt = np.array([acc[k][m] - refv(k) for k in acc if m in acc[k] and all(f"fixed_p{p}" in acc[k] for p in (8, 16, 32))])
            if dlt.size:
                neg = dlt[dlt < 0]
                rows.append([LABEL.get(ref, "Best branch per condition (hindsight)"), LABEL[m], f"{dlt.mean():+.2f}", f"{dlt.min():+.2f}", int((dlt < 0).sum()),
                             int((dlt < -1).sum()), f"{neg.mean():+.2f}" if neg.size else "-"])
    L.append("**Do-no-harm view** - accuracy change relative to a fixed, unadapted single branch (pp):\n")
    L.append(md_table(["Reference", "Method", "mean", "worst case", "# conditions worse", "# worse by > 1 pp", "mean loss when worse"], rows) + "\n")

    # ---- G cost
    L.append("## G. Computational cost\n")
    cb = os.path.join(args.dir, "cost_bench.json")
    if os.path.exists(cb):
        c = json.load(open(cb))
        rows = [[k, f"{v:.3f}", f"{c['ratio_to_fixed'][k]:.2f}x"] for k, v in c["ms_per_image"].items()]
        L.append(f"Measured at batch size {c['batch_size']} on condition {c['condition']} (single device, branches sequential).\n")
        L.append(md_table(["Operation", "ms / image", "ratio to Fixed forward"], rows) + "\n")
    else:
        L.append("`cost_bench.json` not found - run `eval_cifar100c.py --bench` for a consistent-batch-size cost comparison.\n")

    # ---- H hyper-parameters
    hp = os.path.join(args.dir, "tuned_hparams.json")
    L.append("## H. Hyper-parameters\n")
    L.append("```json\n" + (json.dumps(json.load(open(hp)), indent=1) if os.path.exists(hp) else "(defaults were used: tent_lr 1e-3, tau 1.0, ema_momentum 0.9)") + "\n```\n")
    used = {json.dumps(r.get("hparams"), sort_keys=True) for r in recs}
    L.append(f"Hyper-parameters recorded in the shards: {sorted(used)}\n")

    # ---- I numbers for the paper
    L.append("## I. Numbers for the paper (auto-generated - verify against the tables above)\n")
    for sname, _ in sets:
        for a, b in pairs[:4]:
            s = cmp_store.get((sname, a, b))
            if s:
                L.append(f"- {sname}: {LABEL[a]} vs {LABEL[b]}: mean {s['mean']:+.2f} pp over {s['n']} conditions; "
                         f"better in {s['wins']}, tied in {s['ties']}, worse in {s['losses']}; significantly better in "
                         f"{s['sig_better']}, significantly worse in {s['sig_worse']}.")
    if rows and gains:
        L.append(f"- Oracle: mean gain {np.mean(gains):.2f} pp; best branch differs from patch 8 in {int(sum(flips))}/{len(flips)} conditions.")
    L.append("\n> If TTAT-batch is NOT clearly better than Tent and/or the Uniform Ensemble in these tables, the paper's claims must be "
             "rewritten to match - report what the data show.\n")

    text = "\n".join(L)
    open(out_md, "w").write(text)
    print(text)
    print(f"\n[saved {out_md} and {os.path.join(args.dir, 'c100c_all_results.csv')}]")


if __name__ == "__main__":
    main()
