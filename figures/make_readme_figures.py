"""Figures for the README, drawn from the numbers reported in the README tables (see the results files named there)."""
import os
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
B, Y, R, G, GR = "#1f5fbf", "#f2c12e", "#d62728", "#7cc47c", "#9e9e9e"
def style(ax):
    for a in (ax if hasattr(ax, "__iter__") else [ax]):
        a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", alpha=0.3)


fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
reg = ["WT", "TC", "ET"]; x = np.arange(3); w = 0.38
ax[0].bar(x - w / 2, [0.930, 0.904, 0.858], w, color=B, label="U-Net, voxel Dice"); ax[0].bar(x + w / 2, [0.929, 0.903, 0.855], w, color=Y, label="SwinUNETR, voxel Dice")
ax[0].plot(x - w / 2, [0.699, 0.800, 0.732], "o", color=R, ms=8, label="lesion-wise Dice (markers)"); ax[0].plot(x + w / 2, [0.681, 0.787, 0.715], "o", color=R, ms=8)
ax[0].set_xticks(x, reg); ax[0].set_ylim(0.6, 1); ax[0].legend(frameon=False, fontsize=8); ax[0].set_title("252 test cases: equal on voxels, U-Net ahead per lesion", fontsize=10)
m = ["U-Net", "SwinUNETR"]; x2 = np.arange(2)
ax[1].bar(x2 - w / 2, [0.732, 0.715], w, color=GR, label="before"); ax[1].bar(x2 + w / 2, [0.769, 0.759], w, color=G, label="after a 50-voxel size filter")
for xi, (a, b) in zip(x2, [(129, 34), (228, 45)]):
    ax[1].annotate(f"false positives {a} -> {b}", (xi, 0.775), ha="center", fontsize=8)
ax[1].set_xticks(x2, m); ax[1].set_ylim(0.6, 0.82); ax[1].set_ylabel("lesion-wise ET Dice"); ax[1].legend(frameon=False, fontsize=8, loc="upper left")
ax[1].set_title("Tiny false-positive lesions are removable", fontsize=10)
inp = ["all four", "no T1", "no T2", "no FLAIR", "no T1 post-contrast"]; x3 = np.arange(5); w3 = 0.27
for i, (k, v, c) in enumerate([("WT", [0.930, 0.919, 0.907, 0.580, 0.888], B), ("TC", [0.904, 0.883, 0.875, 0.811, 0.252], Y), ("ET", [0.858, 0.830, 0.844, 0.784, 0.024], R)]):
    ax[2].bar(x3 + (i - 1) * w3, v, w3, color=c, label=k)
ax[2].set_xticks(x3, inp, fontsize=8); ax[2].set_ylim(0, 1); ax[2].set_ylabel("Dice, U-Net"); ax[2].legend(frameon=False, fontsize=8)
ax[2].set_title("A missing sequence: contrast carries ET, FLAIR carries WT", fontsize=10)
style(ax); fig.tight_layout(); fig.savefig("segmentation_results.png", dpi=160)
