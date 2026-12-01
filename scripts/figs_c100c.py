"""Figures 2-7 of the paper from the CIFAR-100-C result shards (real data). Fig. 1 (architecture) is made by fig1.py.
Usage: python figs_c100c.py <directory with the *_sK.json/.npz shards written by eval_cifar100c.py>"""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import *                                   # style, panel_letter, save, OUT
from matplotlib.colors import SymLogNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import summarize_c100c as S

if len(sys.argv) < 2:
    sys.exit("usage: python scripts/figs_c100c.py <directory with the per-condition result files of eval_cifar100c.py>")
SHARDS = sys.argv[1]
recs, PS = S.load_shards(SHARDS)
ACC = {(r["corruption"], int(r["severity"])): {k: v * 100 for k, v in r["acc"].items()} for r in recs}
REC = {(r["corruption"], int(r["severity"])): r for r in recs}
ORDER = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
         "gaussian_blur", "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
NICE = {c: c.replace("_", " ").capitalize() for c in ORDER}; NICE["jpeg_compression"] = "JPEG compression"
OUR5 = ["gaussian_noise", "gaussian_blur", "brightness", "contrast", "pixelate"]
M5 = ["fixed_p8", "fixed_p16", "uniform_ensemble", "tent", "ttat_batch_soft"]
LAB = {"fixed_p8": "Fixed p8 (best single branch)", "fixed_p16": "Fixed p16", "uniform_ensemble": "Uniform Ens.", "tent": "Tent (tuned)",
       "ttat_batch_soft": "TTAT-batch (ours)", "ttat_sample_raw_soft": "TTAT-sample (raw)", "ttat_sample_cal_soft": "TTAT-sample (calibrated)"}
COL = {"fixed_p8": "#332288", "fixed_p16": "#6E6E6E", "uniform_ensemble": "#0072B2", "tent": "#D55E00", "ttat_batch_soft": "#009E73",
       "ttat_sample_raw_soft": "#CC79A7", "ttat_sample_cal_soft": "#E6B8D2"}
MRK = {"fixed_p8": "P", "fixed_p16": "s", "uniform_ensemble": "^", "tent": "v", "ttat_batch_soft": "o", "ttat_sample_raw_soft": "D", "ttat_sample_cal_soft": "d"}
BR = {8: "#332288", 16: "#56B4E9", 32: "#E69F00"}; BM = {8: "o", 16: "s", 32: "^"}
SEV = [1, 2, 3, 4, 5]
a = lambda c, s, m: ACC[(c, s)][m]

# ============================================================ Fig 2: accuracy vs severity
def fig2():
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.9))
    for ax, corr, letter in zip(axes.flat[:5], OUR5, "abcde"):
        allv = []
        for m in M5:
            y = [a(corr, s, m) for s in SEV]; allv += y; ours = m == "ttat_batch_soft"
            ax.plot(SEV, y, color=COL[m], marker=MRK[m], lw=2.0 if ours else 1.1, ms=5 if ours else 3.8, zorder=5 if ours else 3,
                    markeredgecolor="white", markeredgewidth=0.5, label=LAB[m])
        ax.set_title(NICE[corr], pad=6); ax.set_xticks(SEV); ax.set_xlabel("Corruption severity"); ax.set_xlim(0.6, 5.4)
        lo, hi = min(allv), max(allv); ax.set_ylim(max(0, lo - 0.08 * (hi - lo) - 1), hi + 0.08 * (hi - lo) + 1)
        panel_letter(ax, letter)
    ax = axes.flat[0]
    ax.annotate("fine branch collapses", xy=(5, a("gaussian_noise", 5, "fixed_p8")), xytext=(2.7, 29.0), fontsize=6.5, color=COL["fixed_p8"],
                ha="center", va="center", arrowprops=dict(arrowstyle="->", color=COL["fixed_p8"], lw=0.8))
    ax = axes.flat[3]
    ax.annotate("Tent collapses\n(%.1f%%)" % a("contrast", 5, "tent"), xy=(5, a("contrast", 5, "tent")), xytext=(3.4, 4.5), fontsize=6.5,
                color=COL["tent"], ha="center", arrowprops=dict(arrowstyle="->", color=COL["tent"], lw=0.8))
    ax = axes.flat[5]; ms = ["fixed_p16", "fixed_p8", "uniform_ensemble", "tent", "ttat_sample_cal_soft", "ttat_sample_raw_soft", "ttat_batch_soft"][::-1]
    mean = {m: np.mean([ACC[k][m] for k in ACC]) for m in ms}
    for i, m in enumerate(ms):
        ours = m == "ttat_batch_soft"
        ax.hlines(i, 46.5, mean[m], color=COL[m], lw=1, alpha=.5)
        ax.plot(mean[m], i, marker=MRK[m], color=COL[m], ms=7 if ours else 5.5, markeredgecolor="white", markeredgewidth=.6, zorder=4)
        ax.text(mean[m] + .12, i, f"{mean[m]:.2f}", va="center", fontsize=6.8, fontweight="bold" if ours else "normal")
    ax.set_yticks(range(len(ms))); ax.set_yticklabels([LAB[m].replace(" (best single branch)", "") for m in ms], fontsize=6.6)
    ax.set_xlim(52.0, 56.0); ax.set_ylim(-.6, len(ms) - .4); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Top-1 accuracy (%)"); ax.set_title("Mean over 80 conditions", pad=6)
    ax.text(-0.80, 1.07, "(f)", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
    for ax in (axes[0, 0], axes[1, 0]): ax.set_ylabel("Top-1 accuracy (%)")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(.5, 1.035), handlelength=2.0, columnspacing=1.2, fontsize=6.6)
    fig.tight_layout(rect=(0, 0, 1, .965), h_pad=1.6, w_pad=1.2); save(fig, "fig2_accuracy_vs_severity")

# ============================================================ Fig 3: gain heatmaps (80 conditions x 3 baselines)
def fig3():
    cmps = [("fixed_p8", "vs. Fixed p8"), ("tent", "vs. Tent"), ("uniform_ensemble", "vs. Uniform Ens.")]
    D = {m: np.full((len(ORDER), 5), np.nan) for m, _ in cmps}; SG = {m: np.full((len(ORDER), 5), "", dtype=object) for m, _ in cmps}
    for i, c in enumerate(ORDER):
        for j, s in enumerate(SEV):
            for m, _ in cmps:
                d, lo, hi, p = S.paired_bootstrap(PS[(c, s)]["ttat_batch_soft"], PS[(c, s)][m])
                D[m][i, j] = d * 100; SG[m][i, j] = S.verdict(d, p)
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 5.3), sharey=True)
    norm = SymLogNorm(linthresh=1.0, linscale=0.7, vmin=-25, vmax=25, base=10)
    for ax, (m, title) in zip(axes, cmps):
        im = ax.imshow(D[m], cmap="BrBG", norm=norm, aspect="auto"); ax.grid(False)
        for sp in ax.spines.values(): sp.set_visible(False)
        for i in range(len(ORDER)):
            for j in range(5):
                v = D[m][i, j]; r, g, b, _ = im.cmap(norm(v)); dark = (0.2126 * r + 0.7152 * g + 0.0722 * b) < .5
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=5.4, color="white" if dark else "#222222",
                        fontweight="bold" if SG[m][i, j] != "ns" else "normal")
        ax.set_xticks(range(5)); ax.set_xticklabels(SEV); ax.set_xlabel("Severity"); ax.set_title(title, fontsize=8, pad=5)
        ax.xaxis.set_label_position("bottom"); ax.tick_params(length=0)
        for b in [2.5, 7.5, 10.5]: ax.axhline(b, color="white", lw=1.8)
    axes[0].set_yticks(range(len(ORDER))); axes[0].set_yticklabels([NICE[c] for c in ORDER], fontsize=6.4)
    cax = fig.add_axes([0.30, 0.055, 0.45, 0.014]); cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    tv = [-20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20]; cb.set_ticks(tv); cb.set_ticklabels([("\u2212" if t < 0 else "") + str(abs(t)) for t in tv])
    cb.ax.minorticks_off(); cb.ax.tick_params(labelsize=6, length=2); cb.set_label("TTAT-batch minus baseline (pp, symmetric-log scale)", fontsize=6.8, labelpad=2)
    fig.subplots_adjust(left=0.17, right=0.995, top=0.94, bottom=0.17, wspace=0.06)
    for m, _ in cmps:
        n_b = int((SG[m] == "better").sum()); n_w = int((SG[m] == "worse").sum()); print(f"  {m}: significantly better {n_b}, worse {n_w}, ns {80 - n_b - n_w}")
    save(fig, "fig3_gain_heatmaps")

# ============================================================ Fig 4: reliability (do-no-harm)
def fig4():
    best = lambda k: max(ACC[k][f"fixed_p{p}"] for p in (8, 16, 32))
    refs = [("vs. Fixed p16 (default model)", lambda k: ACC[k]["fixed_p16"]), ("vs. Fixed p8 (best single branch)", lambda k: ACC[k]["fixed_p8"]),
            ("vs. best branch per condition (hindsight)", best)]
    ms = ["uniform_ensemble", "tent", "ttat_batch_soft"]; rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.2), sharey=True)
    for ax, (title, ref), letter in zip(axes, refs, "abc"):
        ax.axhline(0, color="#333333", lw=0.8, zorder=1)
        for i, m in enumerate(ms):
            d = np.array([ACC[k][m] - ref(k) for k in sorted(ACC)])
            ax.scatter(i + rng.uniform(-.2, .2, d.size), d, s=7, color=COL[m], alpha=.65, edgecolor="none", zorder=3)
            ax.hlines(np.median(d), i - .3, i + .3, color="black", lw=1.4, zorder=4)
            ax.text(i, d.min() - 1.6, f"worst {d.min():+.1f}", ha="center", va="top", fontsize=6.3, color=COL[m], fontweight="bold")
        ax.set_xticks(range(3)); ax.set_xticklabels(["Uniform\nEns.", "Tent", "TTAT-batch"], fontsize=7)
        ax.set_title(title, fontsize=7.4, pad=5); ax.set_ylim(-33, 22); ax.set_xlim(-.6, 2.6); ax.grid(axis="x", visible=False); panel_letter(ax, letter)
    axes[0].set_ylabel("Accuracy change per condition (pp)")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color="#888888", ms=3.5, label="one dot = one of the 80 conditions"),
                        Line2D([], [], color="black", lw=1.4, label="median")], loc="upper center", ncol=2, frameon=False, fontsize=6.6, bbox_to_anchor=(.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, .95), w_pad=.8); save(fig, "fig4_reliability")

# ============================================================ Fig 5: oracle / complementarity
def fig5():
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.9))
    for ax, corr, letter in zip(axes.flat[:5], OUR5, "abcde"):
        best = np.array([max(a(corr, s, f"fixed_p{p}") for p in (8, 16, 32)) for s in SEV]); orc = np.array([REC[(corr, s)]["oracle_acc"] * 100 for s in SEV])
        for x, s in zip(SEV, SEV):
            if best[x - 1] > a(corr, s, "fixed_p8") + 1e-9: ax.axvspan(x - .42, x + .42, color="#F6D5D3", alpha=.75, lw=0, zorder=0)
        ax.fill_between(SEV, best, orc, color="#9A9A9A", alpha=.28, lw=0, zorder=1)
        for p in (8, 16, 32): ax.plot(SEV, [a(corr, s, f"fixed_p{p}") for s in SEV], color=BR[p], marker=BM[p], lw=1.3, ms=4, markeredgecolor="white", markeredgewidth=.5, zorder=4)
        ax.plot(SEV, orc, color="black", ls="--", marker="D", ms=3.4, lw=1.1, zorder=5)
        ax.set_title(NICE[corr], pad=6); ax.set_xticks(SEV); ax.set_xlabel("Corruption severity"); ax.set_xlim(.5, 5.5); panel_letter(ax, letter)
    gain = {c: [REC[(c, s)]["oracle_acc"] * 100 - max(a(c, s, f"fixed_p{p}") for p in (8, 16, 32)) for s in SEV] for c in ORDER}
    flips = {c: sum(max(a(c, s, f"fixed_p{p}") for p in (8, 16, 32)) > a(c, s, "fixed_p8") + 1e-9 for s in SEV) for c in ORDER}
    ax = axes.flat[5]; order = sorted(ORDER, key=lambda c: np.mean(gain[c]))
    for i, c in enumerate(order):
        ax.barh(i, np.mean(gain[c]), color="#C0392B" if flips[c] else "#8C8C8C", height=.72, zorder=3)
        ax.scatter(gain[c], [i] * 5, s=4, color="black", zorder=4, lw=0)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([NICE[c] for c in order], fontsize=5.8); ax.set_xlabel("Oracle gain (pp)"); ax.grid(axis="y", visible=False)
    ax.set_title("Oracle gain per corruption", pad=6); ax.set_xlim(0, 15.5); panel_letter(ax, "f")
    ax.legend(handles=[Patch(facecolor="#C0392B", label="best \u2260 p8 at some severity"), Patch(facecolor="#8C8C8C", label="p8 always best"),
                       Line2D([], [], marker="o", ls="", color="black", ms=2.5, label="single severities")], loc="lower right", frameon=False,
              fontsize=5.3, handlelength=1.1, borderaxespad=0.1)
    for ax in (axes[0, 0], axes[1, 0]): ax.set_ylabel("Top-1 accuracy (%)")
    hs = [Line2D([], [], color=BR[p], marker=BM[p], lw=1.3, ms=4, label=f"patch = {p}") for p in (8, 16, 32)]
    hs += [Line2D([], [], color="black", ls="--", marker="D", ms=3.4, lw=1.1, label="Oracle (best branch per sample)"), Patch(facecolor="#9A9A9A", alpha=.28, label="Oracle headroom"),
           Patch(facecolor="#F6D5D3", label="Ranking flipped (best \u2260 patch 8)")]
    fig.legend(handles=hs, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(.5, 1.035), handlelength=1.6, columnspacing=1.0, fontsize=6.3)
    fig.tight_layout(rect=(0, 0, 1, .965), h_pad=1.6, w_pad=1.2); save(fig, "fig5_oracle_analysis")
    allg = [g for c in ORDER for g in gain[c]]; print("  mean oracle gain %.2f; flips %d/80" % (np.mean(allg), sum(flips[c] for c in ORDER)))

# ============================================================ Fig 6: what the controller does
def fig6():
    from scipy.stats import spearmanr
    fig = plt.figure(figsize=(7.5, 3.8)); gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.05], wspace=.42)
    ax = fig.add_subplot(gs[0]); rows = ORDER[::-1]
    for i, c in enumerate(rows):
        w = REC[(c, 5)]["mean_weights"]["ttat_batch_soft"]; left = 0
        for p in (8, 16, 32):
            ax.barh(i, w[str(p)], left=left, color=BR[p], height=.75, zorder=3, edgecolor="white", lw=.4); left += w[str(p)]
        bp = max((8, 16, 32), key=lambda p: a(c, 5, f"fixed_p{p}")); ax.text(1.02, i, f"p{bp}", va="center", fontsize=6, color="#444444")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([NICE[c] for c in rows], fontsize=6.2); ax.set_xlim(0, 1.0); ax.set_xlabel("Mean branch weight (severity 5)")
    ax.grid(axis="y", visible=False); ax.text(1.02, len(rows) - .1, "best\nbranch", fontsize=5.8, color="#444444", va="bottom"); panel_letter(ax, "a")
    ax.legend(handles=[Patch(facecolor=BR[p], label=f"w(p{p})") for p in (8, 16, 32)], loc="upper center", bbox_to_anchor=(.5, 1.12), ncol=3, frameon=False, fontsize=6.3)
    ax = fig.add_subplot(gs[1]); xs, ys, ss = [], [], []
    for k in sorted(ACC):
        w = REC[k]["mean_weights"]["ttat_batch_soft"]; xs.append(w["32"] - w["8"]); ys.append(a(*k, "fixed_p32") - a(*k, "fixed_p8")); ss.append(k[1])
    sc = ax.scatter(ys, xs, c=ss, cmap="viridis", s=14, edgecolor="white", linewidth=.3, zorder=3); rho = spearmanr(ys, xs)[0]
    ax.axhline(0, color="#999999", lw=.6); ax.axvline(0, color="#999999", lw=.6)
    ax.set_xlabel("Accuracy advantage of the coarse branch: acc(p32) \u2212 acc(p8) (pp)"); ax.set_ylabel("Weight shift toward coarse branch: w(p32) \u2212 w(p8)")
    ax.text(.04, .95, f"Spearman \u03c1 = {rho:.2f}\n(80 conditions)", transform=ax.transAxes, va="top", fontsize=7, bbox=dict(fc="white", ec="#CCCCCC", lw=.5, pad=2.5))
    cb = fig.colorbar(sc, ax=ax, fraction=.04, pad=.02); cb.set_label("severity", fontsize=6.5); cb.ax.tick_params(labelsize=6); panel_letter(ax, "b")
    save(fig, "fig6_controller_behaviour"); print("  spearman %.3f" % rho)

# ============================================================ Fig 7: cost
def fig7():
    cb = json.load(open(f"{SHARDS}/cost_bench.json"))["ms_per_image"]; fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.5, 3.2), gridspec_kw={"width_ratios": [1, 1.1]})
    t8, t16, t32, t3, tt = cb["forward_p8"], cb["forward_p16"], cb["forward_p32"], cb["forward_3_branches"], cb["tent_step"]
    ax.bar(0, t16, .55, color=BR[16], zorder=3); ax.bar(1, tt, .55, color="#D55E00", alpha=.6, hatch="////", edgecolor="white", lw=0, zorder=3)
    bot = 0
    for p, t in ((8, t8), (16, t16), (32, t32)):
        ax.bar(2, t, .55, bottom=bot, color=BR[p], zorder=3); bot += t
    ax.bar(2, t3 - bot, .55, bottom=bot, color="#BBBBBB", zorder=3)
    ax.text(2, t8 / 2, f"p8: {t8:.2f}\n({100 * t8 / t3:.0f}%)", ha="center", va="center", color="white", fontsize=6.4)
    for x, v in ((0, t16), (1, tt), (2, t3)): ax.text(x, v + .06, f"{v:.2f} ms\n{v / t16:.2f}\u00d7", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(range(3)); ax.set_xticklabels(["Fixed p16", "Tent\n(1 adaptation step)", "Uniform Ens. /\nTTAT (3 branches)"], fontsize=6.8)
    ax.set_ylim(0, 5.0); ax.set_ylabel("Time per image (ms), batch size 32"); ax.grid(axis="x", visible=False)
    ax.legend(handles=[Patch(facecolor=BR[8], label="patch-8 branch"), Patch(facecolor=BR[16], label="patch-16 branch"), Patch(facecolor=BR[32], label="patch-32 branch"),
                       Patch(facecolor="#D55E00", alpha=.6, hatch="////", edgecolor="white", label="Tent: fwd + bwd + fwd"), Patch(facecolor="#BBBBBB", label="overhead")],
              loc="upper left", frameon=False, fontsize=5.8, handlelength=1.2); ax.set_title("Cost", pad=6); panel_letter(ax, "a")
    pts = {"fixed_p32": (t32, np.mean([ACC[k]["fixed_p32"] for k in ACC]), "Fixed p32"), "fixed_p16": (t16, np.mean([ACC[k]["fixed_p16"] for k in ACC]), "Fixed p16"),
           "fixed_p8": (t8, np.mean([ACC[k]["fixed_p8"] for k in ACC]), "Fixed p8"), "tent": (tt, np.mean([ACC[k]["tent"] for k in ACC]), "Tent"),
           "uniform_ensemble": (t3, np.mean([ACC[k]["uniform_ensemble"] for k in ACC]), "Uniform Ens."), "ttat_batch_soft": (t3, np.mean([ACC[k]["ttat_batch_soft"] for k in ACC]), "TTAT-batch (ours)")}
    front = ["fixed_p32", "fixed_p16", "tent", "ttat_batch_soft"]; fx = [pts[m][0] for m in front]; fy = [pts[m][1] for m in front]
    bx.step(fx, fy, where="post", color="#BBBBBB", lw=1, ls="--", zorder=1)
    cc = {"fixed_p32": "#E69F00", **COL}; mk = {"fixed_p32": "^", **MRK}
    for m, (x, y, lab) in pts.items():
        bx.plot(x, y, marker=mk[m], color=cc[m], ms=8 if m == "ttat_batch_soft" else 6.5, ls="none", markeredgecolor="white", markeredgewidth=.6, zorder=4)
        dx, dy, ha = {"fixed_p32": (.12, 0, "left"), "fixed_p16": (.12, 0, "left"), "fixed_p8": (-.12, -.15, "right"), "tent": (-.12, .0, "right"),
                      "uniform_ensemble": (-.12, -.28, "right"), "ttat_batch_soft": (-.12, .2, "right")}[m]
        bx.text(x + dx, y + dy, f"{lab} ({y:.1f})", ha=ha, va="center", fontsize=6.5, fontweight="bold" if m == "ttat_batch_soft" else "normal")
    bx.set_xlim(-.2, 4.7); bx.set_ylim(46.5, 56.2); bx.set_xlabel("Time per image (ms)"); bx.set_ylabel("Mean accuracy over 80 conditions (%)")
    bx.set_title("Accuracy\u2013cost trade-off (dashed: non-dominated)", pad=6, fontsize=7.6); panel_letter(bx, "b")
    fig.tight_layout(w_pad=1.6); save(fig, "fig7_efficiency")

if __name__ == "__main__":
    for f in (fig2, fig3, fig4, fig5, fig6, fig7):
        print(f.__name__); f()
