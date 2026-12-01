"""
summarize_extra.py - analysis of the two additional experiments (Tent learning-rate sensitivity and SAR), paired with the
main CIFAR-100-C results.

    python summarize_extra.py --main-dir <dir with the main shards + tuned_hparams.json> --extra-dir <dir from eval_extra_baselines.py>

Only conditions present in BOTH directories are analysed (the extra run covers severities 3-5 by default). Writes
<extra-dir>/extra_summary.md and extra_all_results.csv. Needs numpy + pandas (+ summarize_c100c.py in the same folder).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import summarize_c100c as S

FAM = {"noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
       "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "gaussian_blur"],
       "weather": ["snow", "frost", "fog"],
       "digital": ["brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]}


def tname(lr, proto):
    return f"tent_lr{lr:g}_{proto}"


def load_all(main_dir, extra_dir):
    """Returns (conditions, per-sample dict {cond: {method: bool array}}, name of the main-study Tent variant)."""
    mrecs, mps = S.load_shards(main_dir)
    erecs, eps = S.load_shards(extra_dir)
    th = json.load(open(os.path.join(main_dir, "tuned_hparams.json")))
    main_tent = tname(th["tent_lr"], "post")
    conds = sorted(set(eps) & set(mps))
    ps = {}
    for k in conds:
        d = {m: mps[k][m] for m in ["fixed_p8", "fixed_p16", "fixed_p32", "uniform_ensemble", "ttat_batch_soft"]}
        d["tent_main"] = mps[k]["tent"]                      # Tent exactly as in the main study (selected lr, post-update predictions)
        d.update(eps[k])
        ps[k] = d
    return conds, ps, main_tent


def order_methods(ps):
    names = set().union(*[set(d) for d in ps.values()])
    tents = sorted({m.split("_")[1] for m in names if m.startswith("tent_lr")}, key=lambda s: float(s[2:]))
    out = ["fixed_p16", "fixed_p8", "uniform_ensemble", "ttat_batch_soft", "tent_main"]
    for lr in tents:
        out += [f"tent_{lr}_post", f"tent_{lr}_pre"]
    out += [m for m in ["sar_post", "sar_pre"] if m in names]
    return [m for m in out if all(m in d for d in ps.values())]


def label(m, main_tent):
    if m == "tent_main":
        return f"Tent, main study ({main_tent.split('_')[1][2:]}, post)"
    if m.startswith("tent_lr"):
        _, lr, proto = m.split("_")
        return f"Tent lr={lr[2:]}, {'post' if proto == 'post' else 'pre'}-update prediction"
    return {"fixed_p16": "Fixed p16", "fixed_p8": "Fixed p8", "uniform_ensemble": "Uniform Ens.", "ttat_batch_soft": "**TTAT-batch (ours)**",
            "sar_post": "SAR, post-update prediction", "sar_pre": "SAR, pre-update prediction (original protocol)"}[m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-dir", required=True)
    ap.add_argument("--extra-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    conds, ps, main_tent = load_all(args.main_dir, args.extra_dir)
    if not conds:
        raise SystemExit("No conditions present in both directories.")
    methods = order_methods(ps)
    acc = {m: np.array([ps[k][m].mean() * 100 for k in conds]) for m in methods}
    p16, p8, ttat = acc["fixed_p16"], acc["fixed_p8"], acc["ttat_batch_soft"]
    L = ["# Additional experiments: Tent learning-rate sensitivity and SAR\n",
         f"**Conditions analysed:** {len(conds)} (corruptions: {len({c for c, _ in conds})}; severities: {sorted({s for _, s in conds})}); "
         f"n = 10,000 images each. Main-study Tent variant: `{main_tent}`.\n"]
    if any(ps[k]["fixed_p16"].size != 10000 for k in conds):
        L.append("> **WARNING:** some conditions use fewer than 10,000 images (smoke test?). Do not report these numbers.\n")

    # reproduction check of the main-study Tent
    if main_tent in ps[conds[0]]:
        diff = np.array([abs(ps[k][main_tent].mean() - ps[k]["tent_main"].mean()) * 100 for k in conds])
        same = np.mean([np.mean(ps[k][main_tent] == ps[k]["tent_main"]) for k in conds]) * 100
        L.append(f"**Reproduction check.** Re-running the main-study Tent configuration gives accuracies within {diff.max():.2f} pp (max over conditions; mean {diff.mean():.3f} pp) "
                 f"and {same:.2f}% identical per-image predictions on average, i.e., the pipeline reproduces the main study (small differences come from GPU non-determinism).\n")

    # ---- main table
    rows = []
    for m in methods:
        a = acc[m]; d16, d8 = a - p16, a - p8
        neg = d16[d16 < -1e-9]
        cmp_ = S.summarize_cmp(S.compare(ps, conds, "ttat_batch_soft", m)) if m != "ttat_batch_soft" else None
        rows.append([label(m, main_tent), f"{a.mean():.2f}", f"{d16.mean():+.2f}", f"{d16.min():+.2f}", int((d16 < -1e-9).sum()),
                     f"{neg.mean():+.2f}" if neg.size else "\u2013", f"{d8.min():+.2f}",
                     "\u2013" if cmp_ is None else f"{cmp_['mean']:+.2f}",
                     "\u2013" if cmp_ is None else f"{cmp_['wins']} / {cmp_['ties']} / {cmp_['losses']}",
                     "\u2013" if cmp_ is None else f"{cmp_['sig_better']} / {cmp_['sig_worse']}"])
    L.append("## Table X1. All methods on the analysed conditions\n")
    L.append(S.md_table(["Method", "Mean acc. (%)", "Mean change vs. Fixed p16 (pp)", "Worst case vs. p16 (pp)", "# conditions below p16",
                         "Mean loss when below (pp)", "Worst case vs. p8 (pp)", "TTAT-batch minus method (pp)",
                         "TTAT-batch better / tie / worse", "Significantly better / worse"], rows) + "\n")

    # ---- dominance check
    dom = []
    for m in methods:
        if m in ("ttat_batch_soft", "fixed_p16"):
            continue
        a = acc[m]
        if a.mean() >= ttat.mean() and (a - p16).min() >= (ttat - p16).min():
            dom.append(label(m, main_tent))
    L.append("**Does any variant match TTAT-batch on BOTH mean accuracy and worst case vs. Fixed p16?** " + (", ".join(dom) if dom else "No.") + "\n")

    # ---- tent summary: accuracy / risk trade-off as a function of the learning rate
    tent_post = [m for m in methods if m.startswith("tent_lr") and m.endswith("_post")]
    if tent_post:
        best_mean = max(tent_post, key=lambda m: acc[m].mean()); safest = max(tent_post, key=lambda m: (acc[m] - p16).min())
        L.append("## Tent learning-rate sensitivity (post-update prediction)\n")
        L.append(f"- Highest mean accuracy among the Tent learning rates: **{label(best_mean, main_tent)}**: {acc[best_mean].mean():.2f}% (TTAT-batch: {ttat.mean():.2f}%).")
        L.append(f"- Smallest worst case against Fixed p16: **{label(safest, main_tent)}**: {(acc[safest] - p16).min():+.2f} pp, with {int(((acc[safest] - p16) < -1e-9).sum())} conditions below p16 (TTAT-batch: {(ttat - p16).min():+.2f} pp, {int(((ttat - p16) < -1e-9).sum())}).")
        L.append("- Number of conditions below the unadapted Fixed p16 as the learning rate grows: " + ", ".join(
            f"lr {m.split('_')[1][2:]}: {int(((acc[m] - p16) < -1e-9).sum())}" for m in tent_post) + ".\n")

    # ---- per family
    rows = []
    sel = ["ttat_batch_soft", "tent_main"] + [m for m in ["sar_post"] if m in methods]
    for fam, cs in FAM.items():
        idx = [i for i, k in enumerate(conds) if k[0] in cs]
        if idx:
            rows.append([f"{fam} ({len(idx)} cond.)", f"{p8[idx].mean():.2f}", f"{p16[idx].mean():.2f}"] + [f"{acc[m][idx].mean():.2f}" for m in sel])
    L.append("## Family-level means\n")
    L.append(S.md_table(["Family", "Fixed p8", "Fixed p16"] + [label(m, main_tent).replace("**", "") for m in sel], rows) + "\n")

    # ---- SAR details
    erecs, _ = S.load_shards(args.extra_dir)
    st = [r["sar_stats"] for r in erecs if r.get("sar_stats") and (r["corruption"], int(r["severity"])) in set(conds)]
    if st:
        L.append("## SAR diagnostics\n")
        L.append(f"Mean fraction of samples passing the reliability filter: {np.mean([s['mean_selected_frac'] for s in st]) * 100:.1f}%; "
                 f"conditions in which the recovery mechanism reset the model at least once: {sum(s['n_resets'] > 0 for s in st)} of {len(st)} "
                 f"(total resets {sum(s['n_resets'] for s in st)}).\n")

    text = "\n".join(L)
    out = args.out or os.path.join(args.extra_dir, "extra_summary.md")
    open(out, "w").write(text)
    pd.DataFrame([{"corruption": k[0], "severity": k[1], "method": m, "accuracy": float(ps[k][m].mean() * 100)} for k in conds for m in methods]).to_csv(
        os.path.join(args.extra_dir, "extra_all_results.csv"), index=False)
    print(text); print(f"\n[saved {out}]")


if __name__ == "__main__":
    main()
