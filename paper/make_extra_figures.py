"""Figures 3 and 4 from results/analysis_per_case.csv: false-positive enhancing-tumour lesions per seed with and
without test-time augmentation, and how concentrated they are in the worst cases.

  python paper/make_extra_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BLUE, YELLOW, RED, GREEN = "#1f5fbf", "#e3a800", "#d62728", "#5fa65a"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
D = pd.read_csv(HERE.parent / "results" / "analysis_per_case.csv", dtype={"seed": str})
NAME = {"unet": "U-Net", "swinunetr": "SwinUNETR"}


def per_seed():
    seeds = ["0", "1", "2", "ensemble"]
    fig, ax = plt.subplots(figsize=(6.6, 2.9), dpi=200)
    w = 0.2
    bars = [("unet", 0, BLUE, "U-Net, no TTA"), ("unet", 1, GREEN, "U-Net, TTA"),
            ("swinunetr", 0, RED, "SwinUNETR, no TTA"), ("swinunetr", 1, YELLOW, "SwinUNETR, TTA")]
    for k, (m, t, c, lab) in enumerate(bars):
        v = [D[(D.model == m) & (D.seed == s) & (D.tta == t)].fp_lesions_ET.sum() for s in seeds]
        xs = np.arange(len(seeds)) + (k - 1.5) * w
        ax.bar(xs, v, w, color=c, label=lab)
        for x, y in zip(xs, v):
            ax.text(x, y + 3, str(y), ha="center", fontsize=6.5)
    ax.set_xticks(range(len(seeds)), ["seed 0", "seed 1", "seed 2", "seed ensemble"])
    ax.set_ylabel("false-positive ET lesions\n(252 test cases)"); ax.set_ylim(0, 290); ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=4, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(); fig.savefig(HERE / "fig_fp_seeds.png"); fig.savefig(HERE / "fig_fp_seeds.pdf")


def concentration():
    fig, ax = plt.subplots(figsize=(4.8, 3.0), dpi=200)
    for m, c in (("unet", BLUE), ("swinunetr", RED)):
        v = np.sort(D[(D.model == m) & (D.seed == "ensemble") & (D.tta == 0)].fp_lesions_ET.to_numpy())[::-1]
        cum = 100 * np.cumsum(v) / v.sum()
        ax.plot(np.arange(1, len(v) + 1), cum, color=c, lw=1.8, label=f"{NAME[m]} ({v.sum()} lesions)")
        ax.scatter([5], [cum[4]], color=c, s=25, zorder=3)
        ax.annotate(f"{cum[4]:.0f}% in 5 cases", (5, cum[4]), xytext=(10, -14 if m == "unet" else 8),
                    textcoords="offset points", fontsize=7, color=c)
    ax.set_xscale("log"); ax.set_xlim(1, 252)
    ax.set_xlabel("worst test cases (ranked by false-positive ET lesions)")
    ax.set_ylabel("share of all false-positive\nET lesions (%)"); ax.set_ylim(0, 102); ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(HERE / "fig_fp_concentration.png"); fig.savefig(HERE / "fig_fp_concentration.pdf")


if __name__ == "__main__":
    per_seed(); concentration(); print("wrote figures")
