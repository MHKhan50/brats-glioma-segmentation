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


def tumour_box(masks: list, slices: list, margin: int = 12) -> tuple:
    """Square in-plane crop (x0, x1, y0, y1) around all tumour and predicted voxels on the shown slices."""
    union = np.zeros(masks[0].shape[1:3], bool)
    for m in masks:
        for z in slices:
            union |= m[:, :, :, z].any(0)
    if not union.any():
        return 0, masks[0].shape[1], 0, masks[0].shape[2]
    xs, ys = np.nonzero(union)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + margin
    nx, ny = union.shape
    x0, y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
    return x0, int(min(cx + half, nx)), y0, int(min(cy + half, ny))


def render(img: np.ndarray, ref: np.ndarray, preds: dict, slices: list, path: str, title: str = "",
           zoom: int = 4) -> None:
    """Rows: reference and each model; columns: slices. Cropped around the tumour and shown with smooth
    (order-1) upsampling of the masks and cubic upsampling of the image, so the 128^3 grid is not drawn as blocks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colours = {"oedema": "#E3A800", "necrotic core": "#5FA65A", "enhancing tumour": "#1F4E9C"}
    rows = [("Reference", ref, None)] + [(NAMES.get(k, k), p, false_positive_mask(p[2], ref[2])) for k, p in preds.items()]
    x0, x1, y0, y1 = tumour_box([ref] + list(preds.values()), slices)
    fig, axes = plt.subplots(len(rows), len(slices), figsize=(2.4 * len(slices), 2.4 * len(rows) + 0.5), dpi=200)
    axes = np.atleast_2d(axes)
    for r, (name, m, fp) in enumerate(rows):
        exclusive = [m[0] & ~m[1], m[1] & ~m[2], m[2]]   # oedema only, core without ET, ET
        for c, z in enumerate(slices):
            ax = axes[r, c]
            crop = lambda a: np.rot90(a[x0:x1, y0:y1])
            ax.imshow(ndimage.zoom(crop(img[:, :, z]).astype(np.float32), zoom, order=3), cmap="gray")
            for region, col in zip(exclusive, colours.values()):
                sm = ndimage.zoom(crop(region[:, :, z]).astype(np.float32), zoom, order=1) > 0.5
                if sm.any():
                    rgba = np.zeros(sm.shape + (4,))
                    rgba[..., :3] = matplotlib.colors.to_rgb(col)
                    rgba[..., 3] = 0.5 * sm
                    ax.imshow(rgba)
            if fp is not None and fp[:, :, z].any():
                f = ndimage.zoom(crop(ndimage.binary_dilation(fp[:, :, z], iterations=2)).astype(np.float32), zoom,
                                 order=1)
                ax.contour(f, levels=[0.5], colors="#C8102E", linewidths=1.6)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(name, fontsize=11)
            if r == 0:
                ax.set_title(f"slice {z}", fontsize=10)
    fig.legend([Patch(color=c) for c in colours.values()] + [Patch(facecolor="none", edgecolor="#C8102E")],
               list(colours) + ["false-positive ET"], ncol=4, fontsize=9.5, frameon=False, loc="lower center")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97 if title else 1))
    fig.savefig(path); fig.savefig(str(path).replace(".png", ".pdf")); plt.close(fig)


def redraw(npz_file: str, path: str) -> None:
    """Draw the case figure again from the arrays saved by run() (no data, model or GPU needed)."""
    z = np.load(npz_file)
    preds = {k[5:]: z[k] for k in z.files if k.startswith("pred_")}
    render(z["img"], z["ref"], preds, [int(v) for v in z["slices"]], path)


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
    np.savez_compressed(out / "case_arrays.npz", img=img, ref=ref, slices=np.array(slices),
                        **{f"pred_{k}": v for k, v in preds.items()})
    info = {"case_id": case, "slices": slices,
            "false_positive_ET_components_model_space": {k: int(ndimage.label(false_positive_mask(p[2], ref[2]),
                                                                              CONNECTIVITY)[1]) for k, p in preds.items()}}
    (out / "case_figure.json").write_text(json.dumps(info, indent=1))
    return info
