"""Fig. 8: accuracy-risk trade-off of the gradient-based variants versus TTAT-batch.
python fig8_risk_tradeoff.py --main-dir <main shards> --extra-dir <extra shards> --out-dir <where to write fig8_risk_tradeoff.png/.pdf>"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import summarize_extra as E

mpl.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": .5,
                     "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.dpi": 300})
ap = argparse.ArgumentParser(); ap.add_argument("--main-dir", required=True); ap.add_argument("--extra-dir", required=True); ap.add_argument("--out-dir", default=".")
args = ap.parse_args()
conds, ps, main_tent = E.load_all(args.main_dir, args.extra_dir); methods = E.order_methods(ps)
acc = {m: np.array([ps[k][m].mean() * 100 for k in conds]) for m in methods}; p16 = acc["fixed_p16"]
d16 = {m: acc[m] - p16 for m in methods}
tent_lrs = sorted({m.split("_")[1] for m in methods if m.startswith("tent_lr")}, key=lambda s: float(s[2:]))
shades = plt.cm.Oranges(np.linspace(0.45, 0.95, max(1, len(tent_lrs))))
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.5, 3.4), gridspec_kw={"width_ratios": [1.05, 1]})

# (a) mean accuracy vs worst case
xs = [d16[f"tent_{lr}_post"].min() for lr in tent_lrs]; ys = [acc[f"tent_{lr}_post"].mean() for lr in tent_lrs]
ax.plot(xs, ys, color="#D55E00", lw=1, ls="-", zorder=2)
for lr, x, y, c in zip(tent_lrs, xs, ys, shades):
    ax.scatter(x, y, s=34, color=c, edgecolor="#8A3B00", linewidth=.6, zorder=4, marker="v")
    ax.annotate(f"lr {lr[2:]}", (x, y), textcoords="offset points", xytext=(5, 3), fontsize=6.2, color="#8A3B00")
if all(f"tent_{lr}_pre" in acc for lr in tent_lrs):
    ax.plot([d16[f"tent_{lr}_pre"].min() for lr in tent_lrs], [acc[f"tent_{lr}_pre"].mean() for lr in tent_lrs], color="#D55E00", lw=.8, ls=":", marker="v", mfc="white", ms=4.5, zorder=3)
pts = [("fixed_p16", "#6E6E6E", "s", "Fixed p16"), ("fixed_p8", "#332288", "P", "Fixed p8"), ("uniform_ensemble", "#0072B2", "^", "Uniform Ens."),
       ("ttat_batch_soft", "#009E73", "o", "TTAT-batch (ours)"), ("sar_post", "#7B3294", "D", "SAR"), ("sar_pre", "#7B3294", "D", "SAR (pre-update)")]
for m, c, mk, lab in pts:
    if m in acc:
        x, y = d16[m].min(), acc[m].mean()
        ax.scatter(x, y, s=60 if m == "ttat_batch_soft" else 38, color=c if m != "sar_pre" else "white", edgecolor=c, marker=mk, linewidth=.9, zorder=5)
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=(6, {"fixed_p8": -9, "sar_pre": -12}.get(m, 4)), fontsize=6.5, color=c, fontweight="bold" if m == "ttat_batch_soft" else "normal")
ax.axvline(0, color="#999999", lw=.7)
ax.set_xlabel("Worst-case accuracy change vs. Fixed p16 (pp)  \u2192 safer"); ax.set_ylabel(f"Mean accuracy over {len(conds)} conditions (%)")
ax.set_title("Accuracy\u2013risk trade-off", pad=6); ax.text(-0.13, 1.07, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold")

# (b) empirical CDF of the per-condition change vs Fixed p16
grid = np.linspace(min(v.min() for v in d16.values()) - 1, max(v.max() for v in d16.values()) + 1, 600)
ecdf = lambda v: np.array([(v <= g).mean() for g in grid])
for lr, c in zip(tent_lrs, shades):
    bx.plot(grid, ecdf(d16[f"tent_{lr}_post"]), color=c, lw=1.1, label=f"Tent lr {lr[2:]}")
for m, c, lab, ls in [("uniform_ensemble", "#0072B2", "Uniform Ens.", "-"), ("ttat_batch_soft", "#009E73", "TTAT-batch (ours)", "-"), ("sar_post", "#7B3294", "SAR", "--")]:
    if m in acc:
        bx.plot(grid, ecdf(d16[m]), color=c, lw=2.0 if m == "ttat_batch_soft" else 1.2, ls=ls, label=lab)
bx.axvline(0, color="#999999", lw=.7)
bx.set_xlabel("Accuracy change vs. Fixed p16 (pp)"); bx.set_ylabel("Fraction of conditions \u2264 x")
bx.set_title("Distribution of the change", pad=6); bx.legend(frameon=False, loc="upper left", ncol=1); bx.text(-0.13, 1.07, "(b)", transform=bx.transAxes, fontsize=9, fontweight="bold")
fig.tight_layout(w_pad=1.8)
os.makedirs(args.out_dir, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(args.out_dir, f"fig8_risk_tradeoff.{ext}"), bbox_inches="tight", facecolor="white")
print("saved fig8_risk_tradeoff in", args.out_dir)
