"""Lesion-wise Dice and HD95, following the BraTS 2023 definition (re-implemented here, not the official container).

Per region: the reference is split into connected components (26-connectivity) and components smaller than
50 voxels are dropped. Each reference lesion is dilated by 3 voxels; every predicted component that touches the
dilated lesion is matched to it, and the lesion is scored against the union of its matched predictions (missed:
Dice 0, HD95 374). Predicted components that touch no dilated lesion are false positives, scored Dice 0 and HD95 374.
The lesion-wise score is the sum over lesions divided by (reference lesions + false positives). With no reference
lesion and no prediction, Dice is 1 and HD95 is 0.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .metrics import dice, hd95

MIN_LESION, DILATION, MISSED_HD95 = 50, 3, 374.0
CONNECTIVITY = np.ones((3, 3, 3), bool)


def _crop(*masks, margin: int = DILATION + 2):
    """Smallest box (with a margin) around all given masks, so distances are computed on a small array."""
    any_mask = np.zeros_like(masks[0], bool)
    for m in masks:
        any_mask |= m
    idx = np.argwhere(any_mask)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, any_mask.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    return [m[sl] for m in masks]


def lesion_scores(pred: np.ndarray, ref: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> dict:
    pred, ref = pred.astype(bool), ref.astype(bool)
    ref_lab, n_ref = ndimage.label(ref, CONNECTIVITY)
    sizes = np.bincount(ref_lab.ravel())
    keep = [i for i in range(1, n_ref + 1) if sizes[i] >= MIN_LESION]
    pred_lab, n_pred = ndimage.label(pred, CONNECTIVITY)
    if not keep and n_pred == 0:
        return {"lw_dice": 1.0, "lw_hd95": 0.0, "lesions": 0, "false_positives": 0, "missed": 0}
    matched_pred = set()
    dices, hds, missed = [], [], 0
    boxes = ndimage.find_objects(ref_lab)
    for i in keep:
        # dilate inside a box around the lesion only (much faster than on the whole volume)
        box = tuple(slice(max(b.start - DILATION, 0), min(b.stop + DILATION, n)) for b, n in zip(boxes[i - 1], ref.shape))
        grown = ndimage.binary_dilation(ref_lab[box] == i, CONNECTIVITY, iterations=DILATION)
        ids = set(np.unique(pred_lab[box][grown])) - {0}
        lesion = ref_lab == i
        matched_pred |= ids
        if not ids:
            dices.append(0.0); hds.append(MISSED_HD95); missed += 1
            continue
        p = np.isin(pred_lab, list(ids))
        lc, pc = _crop(lesion, p)
        dices.append(dice(pc, lc))
        hds.append(min(hd95(pc, lc, spacing), MISSED_HD95))
    fp = n_pred - len(matched_pred)
    total = len(keep) + fp
    return {"lw_dice": float((sum(dices)) / total), "lw_hd95": float((sum(hds) + fp * MISSED_HD95) / total),
            "lesions": len(keep), "false_positives": int(fp), "missed": missed}
