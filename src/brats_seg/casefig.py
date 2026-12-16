"""One test case drawn slice by slice: reference, U-Net and SwinUNETR seed ensembles (no TTA), with the predicted
enhancing-tumour components that touch no reference lesion (false positives) outlined.

The case is chosen from the per-case results, not by eye: among test cases where both models reach ET Dice >= 0.80,
the one where SwinUNETR has the most false-positive ET lesions more than the U-Net (at most 8, so the case is typical
rather than pathological). Drawn in the 128^3 model space on the T1 contrast-enhanced image.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from .lesionwise import CONNECTIVITY
from .regions import enforce_nesting, labels_to_regions

DILATION = 3
NAMES = {"unet": "3D U-Net", "swinunetr": "SwinUNETR"}


def pick_case(per_case_csv: str) -> str:
    d = pd.read_csv(per_case_csv, dtype={"seed": str})
    e = d[(d.seed == "ensemble") & (d.tta == 0)]
    w = e.pivot_table(index="case_id", columns="model", values=["dice_ET", "fp_lesions_ET"])
    ok = (w[("dice_ET", "unet")] >= 0.80) & (w[("dice_ET", "swinunetr")] >= 0.80) & \
         (w[("fp_lesions_ET", "swinunetr")] <= 8)
    w = w[ok]
    excess = w[("fp_lesions_ET", "swinunetr")] - w[("fp_lesions_ET", "unet")]
    best = excess[excess == excess.max()].index
    return str(w.loc[best, ("dice_ET", "unet")].idxmax())


def false_positive_mask(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Predicted components that do not touch the reference dilated by DILATION voxels."""
    lab, n = ndimage.label(pred.astype(bool), CONNECTIVITY)
    near = ndimage.binary_dilation(ref.astype(bool), CONNECTIVITY, iterations=DILATION)
    out = np.zeros(pred.shape, bool)
    for i in range(1, n + 1):
        comp = lab == i
        if not (comp & near).any():
            out |= comp
    return out


def pick_slices(ref_et: np.ndarray, fp: np.ndarray, k: int = 3, gap: int = 6) -> list:
    """Axial slice with most reference ET, then the slices with most false-positive voxels."""
    chosen = [int(ref_et.sum(axis=(0, 1)).argmax())]
    for z in np.argsort(-fp.sum(axis=(0, 1))):
        if len(chosen) == k or fp[:, :, z].sum() == 0:
            break
        if all(abs(int(z) - c) >= gap for c in chosen):
            chosen.append(int(z))
    area = ref_et.sum(axis=(0, 1))
    for z in np.argsort(-area):  # fill with other tumour slices if there are few false positives
        if len(chosen) == k:
            break
        if all(abs(int(z) - c) >= gap for c in chosen):
            chosen.append(int(z))
    return sorted(chosen)


def render(img: np.ndarray, ref: np.ndarray, preds: dict, slices: list, path: str, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    cmap = ListedColormap(["#e3a800", "#5fa65a", "#1f5fbf"])  # oedema, necrotic core, enhancing tumour
    rows = [("Reference", ref, None)] + [(NAMES.get(k, k), p, false_positive_mask(p[2], ref[2])) for k, p in preds.items()]
    fig, axes = plt.subplots(len(rows), len(slices), figsize=(2.3 * len(slices), 2.3 * len(rows)), dpi=200)
    for r, (name, m, fp) in enumerate(rows):
        lab = np.zeros(m.shape[1:], int)
        lab[m[0] > 0] = 1
        lab[m[1] > 0] = 2
        lab[m[2] > 0] = 3
        for c, z in enumerate(slices):
            ax = axes[r, c]
            ax.imshow(np.rot90(img[:, :, z]), cmap="gray")
            show = np.ma.masked_equal(np.rot90(lab[:, :, z]), 0)
            ax.imshow(show - 1, cmap=cmap, vmin=0, vmax=2, alpha=0.55, interpolation="nearest")
            if fp is not None and fp[:, :, z].any():
                ax.contour(np.rot90(ndimage.binary_dilation(fp[:, :, z], iterations=2)), levels=[0.5],
                           colors="#d62728", linewidths=1.2)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(name, fontsize=9)
            if r == 0:
                ax.set_title(f"slice {z}", fontsize=8)
    fig.legend([Patch(color="#e3a800"), Patch(color="#5fa65a"), Patch(color="#1f5fbf"),
                Patch(facecolor="none", edgecolor="#d62728")],
               ["oedema", "necrotic core", "enhancing tumour", "false-positive ET"], ncol=4, fontsize=7.5,
               frameon=False, loc="lower center")
    if title:
        fig.suptitle(title, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97 if title else 1))
    fig.savefig(path); fig.savefig(str(path).replace(".png", ".pdf")); plt.close(fig)


def run(data_dir: str, run_dir: str, out_dir: str, per_case_csv: str, case: str = "", seeds=(0, 1, 2)) -> dict:
    import torch

    from .train import CaseDataset, build_model, predict_volume
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    case = case or pick_case(per_case_csv)
    f = Path(data_dir) / "images" / f"{case}.npy"
    arr = np.load(f)
    img = arr[1].astype(np.float32)  # T1 contrast-enhanced
    ref = labels_to_regions(arr[4])
    x, _ = CaseDataset([str(f)], False)[0]
    preds = {}
    for name in ("unet", "swinunetr"):
        probs = []
        for s in seeds:
            m = build_model(name)
            m.load_state_dict(torch.load(Path(run_dir) / f"{name}_s{s}_best.pt", map_location="cpu")["state_dict"])
            probs.append(predict_volume(m.to(dev).eval(), x.to(dev)).cpu().numpy())
        preds[name] = enforce_nesting(np.mean(probs, 0) >= 0.5)
    fp_swin = false_positive_mask(preds["swinunetr"][2], ref[2])
    slices = pick_slices(ref[2], fp_swin)
    render(img, ref, preds, slices, str(out / "case_figure.png"))
    info = {"case_id": case, "slices": slices,
            "false_positive_ET_components_model_space": {k: int(ndimage.label(false_positive_mask(p[2], ref[2]),
                                                                              CONNECTIVITY)[1]) for k, p in preds.items()}}
    (out / "case_figure.json").write_text(json.dumps(info, indent=1))
    return info
