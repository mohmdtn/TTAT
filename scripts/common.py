"""Shared plotting style for the figure scripts. Output folder: environment variable TTAT_FIG_DIR (default: ./figures)."""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = os.environ.get("TTAT_FIG_DIR", "figures")
_avail = {f.name for f in font_manager.fontManager.ttflist}
FONT = "Liberation Sans" if "Liberation Sans" in _avail else ("Arial" if "Arial" in _avail else "DejaVu Sans")
mpl.rcParams.update({
    "font.family": FONT, "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.4, "lines.markersize": 4.5, "figure.dpi": 150,
    "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.default": "regular", "axes.grid": True,
    "grid.color": "#E6E6E6", "grid.linewidth": 0.5, "axes.axisbelow": True,
})

def panel_letter(ax, letter):
    ax.text(-0.02, 1.07, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")

def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", f"{OUT}/{name}")
