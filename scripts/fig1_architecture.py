from common import *
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch

fig, ax = plt.subplots(figsize=(7.5, 4.15))
ax.set_xlim(0, 150); ax.set_ylim(-8, 84); ax.axis("off"); ax.grid(False)

C_PE, E_PE = "#FCE9CC", "#E69F00"
C_ENC, E_ENC = "#DCE9F7", "#3D6FA8"
C_CTL, E_CTL = "#E4F4EC", "#009E73"
GR = "#555555"

def box(x0, y0, x1, y1, fc, ec, lw=0.9, ls="-", r=1.2, z=2):
    p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p); return p

def arrow(x0, y0, x1, y1, color=GR, lw=0.9, ms=6, z=3, style="-|>"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, lw=lw,
                                 color=color, zorder=z, shrinkA=0, shrinkB=0))

rows = {8: 62, 16: 39, 32: 16}
ntok = {8: 12, 16: 6, 32: 3}

# ---- input image ----
box(2, 31.5, 15, 46.5, "#F4F4F4", GR, lw=0.8, r=0.6)
rng = np.random.default_rng(3)
xx, yy = np.meshgrid(np.linspace(3, 14, 60), np.linspace(33, 45, 60))
img = np.sin(xx * 0.9) * np.cos(yy * 1.1) + 0.35 * rng.standard_normal(xx.shape)
ax.imshow(img, extent=(3, 14, 33, 45), cmap="Greys", alpha=0.55, zorder=3, aspect="auto", interpolation="bilinear")
ax.text(8.5, 28.2, "Input image $x$", ha="center", va="top", fontsize=7)
ax.text(8.5, 24.0, "(possibly shifted\nat test time)", ha="center", va="top", fontsize=6, color="#555555")

# ---- three granularities ----
for p, yc in rows.items():
    n = ntok[p]
    gx0, gx1 = 20.5, 31.5
    gy0, gy1 = yc - 5.5, yc + 5.5
    ax.add_patch(Rectangle((gx0, gy0), gx1 - gx0, gy1 - gy0, fc="#F4F4F4", ec=GR, lw=0.7, zorder=2))
    for k in range(1, n):
        t = k / n
        ax.plot([gx0 + t * (gx1 - gx0)] * 2, [gy0, gy1], color="#8A8A8A", lw=0.35 if n > 6 else 0.6, zorder=3)
        ax.plot([gx0, gx1], [gy0 + t * (gy1 - gy0)] * 2, color="#8A8A8A", lw=0.35 if n > 6 else 0.6, zorder=3)
    ax.text((gx0 + gx1) / 2, gy0 - 0.9, f"$p={p}$\n{n * n} tokens", ha="center", va="top", fontsize=6.2, linespacing=1.05)
    arrow(15.2, 39, gx0 - 0.4, yc, lw=0.8)
    # patch embedding (granularity specific)
    box(36.2, yc - 6, 54.2, yc + 6, C_PE, E_PE)
    ax.text(45.2, yc + 1.6, f"Patch embed $\\mathrm{{PE}}_{{{p}}}$", ha="center", va="center", fontsize=6.6, fontweight="bold")
    ax.text(45.2, yc - 2.6, f"conv $k{{=}}s{{=}}{p}$ + $\\mathrm{{Pos}}_{{{p}}}$", ha="center", va="center", fontsize=6.0)
    arrow(gx1 + 0.3, yc, 35.8, yc)
    arrow(54.5, yc, 59.6, yc)
    # per-branch logits
    box(88, yc - 4, 98, yc + 4, "white", GR, lw=0.8)
    ax.text(93, yc, f"$\\hat{{y}}_{{{p}}}$", ha="center", va="center", fontsize=8)
    arrow(83.4, yc, 87.6, yc)

# ---- shared encoder ----
box(60, 5, 83, 71, C_ENC, E_ENC, lw=1.1, r=1.6)
ax.text(71.5, 44, "Shared\nTransformer\nencoder", ha="center", va="center", fontsize=7.6, fontweight="bold")
ax.text(71.5, 31.5, "$L=12$ blocks\n+ shared [CLS] token\n+ shared head", ha="center", va="center", fontsize=6.3)
ax.text(71.5, 15.5, "$\\theta$ shared by all\ngranularities;\nfrozen at test time", ha="center", va="center",
        fontsize=6.3, color=E_ENC, style="italic")

# ---- controller ----
box(104, 3, 149, 71, C_CTL, E_CTL, lw=1.1, ls=(0, (4, 2)), r=2.2)
ax.text(126.5, 67.2, "Granularity Controller", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#006B4F")
steps = [
    (52.5, 63.0, "(1) Per-branch entropy", r"$H_g(x)=-\sum_c p_{g,c}\,\log p_{g,c}$"),
    (38.5, 49.0, "(2) Smooth over test batches", r"$\bar{H}_g=\mathrm{EMA}_t\,[\,\mathrm{mean}_i\,H_g(x_i)\,]$"),
    (24.5, 35.0, "(3) Branch weights", r"$w_g=\mathrm{softmax}_g\,(-\bar{H}_g/\tau)$"),
]
for y0, y1, t1, t2 in steps:
    box(107, y0, 146, y1, "white", E_CTL, lw=0.8, r=1.0)
    ax.text(126.5, y1 - 2.2, t1, ha="center", va="center", fontsize=6.6, fontweight="bold")
    ax.text(126.5, y0 + 3.9, t2, ha="center", va="center", fontsize=6.2)
arrow(126.5, 52.5, 126.5, 49.2, color=E_CTL); arrow(126.5, 38.5, 126.5, 35.2, color=E_CTL)
# weighted sum node
sx, sy = 126.5, 13.2
ax.add_patch(Circle((sx, sy), 3.1, fc="white", ec=E_CTL, lw=1.0, zorder=3))
ax.text(sx, sy - 0.1, "\u03a3", ha="center", va="center", fontsize=9, fontweight="bold", color="#006B4F", zorder=4)
arrow(126.5, 24.5, sx, sy + 3.3, color=E_CTL)
ax.text(sx, 6.8, r"$\hat{y}=\sum_g w_g\,\hat{y}_g$  (final prediction)", ha="center", va="center", fontsize=6.6)
ax.text(sx + 1.8, 19.0, "$w_g$", ha="left", va="center", fontsize=6.6, color="#006B4F")

# bus from the logits to the controller
bx = 101.0
for yc in rows.values():
    ax.plot([98.3, bx], [yc, yc], color=GR, lw=0.9, zorder=3)
ax.plot([bx, bx], [sy, rows[8]], color=GR, lw=0.9, zorder=3)
arrow(bx, 58.7, 106.6, 58.7, lw=0.9)
ax.plot([bx, bx], [58.7, rows[8]], color=GR, lw=0.9, zorder=3)
arrow(bx, sy, sx - 3.4, sy, lw=0.9)
ax.text(bx - 0.6, 9.5, "logits", rotation=90, fontsize=5.8, color="#666666", ha="right", va="bottom")

# ---- phase brackets ----
def bracket(x0, x1, y, text, color):
    ax.plot([x0, x1], [y, y], color=color, lw=1.0)
    ax.plot([x0, x0], [y, y - 1.6], color=color, lw=1.0); ax.plot([x1, x1], [y, y - 1.6], color=color, lw=1.0)
    ax.text((x0 + x1) / 2, y + 1.3, text, ha="center", va="bottom", fontsize=7, fontweight="bold", color=color)
bracket(2, 98, 76.6, "Offline training: sandwich rule \u2014 every step forwards all granularities, shared $\\theta$", "#3D6FA8")
bracket(104, 149, 76.6, "Test time: gradient-free", "#006B4F")

# ---- legend ----
lx = 2
for fc, ec, lab, w in [(C_PE, E_PE, "granularity-specific", 31), (C_ENC, E_ENC, "shared across granularities", 40),
                       (C_CTL, E_CTL, "test-time controller (no backward pass, no parameter update)", 80)]:
    ax.add_patch(Rectangle((lx, -6.2), 3.2, 2.6, fc=fc, ec=ec, lw=0.8))
    ax.text(lx + 4.4, -4.9, lab, ha="left", va="center", fontsize=6.4)
    lx += w + 5
save(fig, "fig1_architecture")
