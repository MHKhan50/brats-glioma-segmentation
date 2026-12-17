"""Size of false-positive lesions, and whether removing small predicted components helps (v0.4).

For each model's seed ensemble (no test-time augmentation, as in the paper's 228-vs-129 count), every predicted
connected component (26-connectivity) of every region is recorded with its size in voxels and mm³, its mean and
maximum ensemble probability, and whether it is a true detection or a false positive under the same matching as the
lesion-wise metric (reference lesions of at least 50 voxels, dilated by 3 voxels; a predicted component that touches
none of them is a false positive).

Then a component-size filter is tested on enhancing tumour (ET): predicted ET components smaller than T voxels are
removed (those voxels stay in the tumour core, so WT and TC do not change). T is chosen on the validation cases by
mean lesion-wise ET Dice, separately for each model, and the test cases are scored once with that T.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from .lesionwise import CONNECTIVITY, DILATION, MIN_LESION, lesion_scores
from .metrics import dice
from .postprocess import paired_bootstrap
from .regions import REGIONS, enforce_nesting, labels_to_regions

SIZE_THRESHOLDS = (0, 10, 20, 50, 100, 200, 500)


def matchable(ref: np.ndarray) -> np.ndarray:
    """Union of reference lesions of at least MIN_LESION voxels, each dilated by DILATION voxels."""
    lab, n = ndimage.label(ref.astype(bool), CONNECTIVITY)
    out = np.zeros(ref.shape, bool)
    if n == 0:
        return out
    sizes = np.bincount(lab.ravel())
    for i, box in enumerate(ndimage.find_objects(lab), start=1):
        if sizes[i] < MIN_LESION:
            continue
        sl = tuple(slice(max(b.start - DILATION, 0), min(b.stop + DILATION, s)) for b, s in zip(box, ref.shape))
        out[sl] |= ndimage.binary_dilation(lab[sl] == i, CONNECTIVITY, iterations=DILATION)
    return out


def components(pred: np.ndarray, ref: np.ndarray, prob: np.ndarray, voxel_mm3: float = 1.0) -> list:
    lab, n = ndimage.label(pred.astype(bool), CONNECTIVITY)
    if n == 0:
        return []
    zone = matchable(ref)
    idx = np.arange(1, n + 1)
    sizes = ndimage.sum_labels(np.ones(lab.shape), lab, idx)
    touch = ndimage.maximum(zone, lab, idx)
    mean_p = ndimage.mean(prob, lab, idx)
    max_p = ndimage.maximum(prob, lab, idx)
    return [{"voxels": int(s), "mm3": round(float(s) * voxel_mm3, 1), "false_positive": not bool(t),
             "mean_prob": round(float(mp), 3), "max_prob": round(float(xp), 3)}
            for s, t, mp, xp in zip(sizes, touch, mean_p, max_p)]


def remove_small(mask: np.ndarray, t: int) -> np.ndarray:
    if t <= 0 or not mask.any():
        return mask.astype(bool)
    lab, n = ndimage.label(mask.astype(bool), CONNECTIVITY)
    sizes = np.bincount(lab.ravel())
    keep = sizes >= t
    keep[0] = False
    return keep[lab]


def score_et(et_pred: np.ndarray, et_ref: np.ndarray, spacing, thresholds=SIZE_THRESHOLDS) -> list:
    rows = []
    for t in thresholds:
        p = remove_small(et_pred, t)
        lw = lesion_scores(p, et_ref, spacing)
        rows.append({"threshold": t, "lw_dice_ET": lw["lw_dice"], "lw_hd95_ET": lw["lw_hd95"],
                     "fp_lesions_ET": lw["false_positives"], "missed_ET": lw["missed"], "dice_ET": dice(p, et_ref)})
    return rows


def run(data_dir: str, run_dir: str, out_dir: str, names=("unet", "swinunetr"), seeds=(0, 1, 2), limit: int = 0) -> Path:
    import torch

    from .evaluate import to_native
    from .train import CaseDataset, build_model, predict_volume
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    comp_csv, score_csv = out / "components.csv", out / "size_filter_scores.csv"
    done = set()
    if score_csv.exists():
        old = pd.read_csv(score_csv)
        done = set(zip(old["model"], old["case_id"]))
    cases = [c for c in json.loads((Path(data_dir) / "cases.json").read_text()) if c["split"] in ("val", "test")]
    if limit:
        cases = [c for c in cases if c["split"] == "val"][:limit] + [c for c in cases if c["split"] == "test"][:limit]
    for name in names:
        models = []
        for s in seeds:
            m = build_model(name)
            m.load_state_dict(torch.load(Path(run_dir) / f"{name}_s{s}_best.pt", map_location="cpu")["state_dict"])
            models.append(m.to(dev).eval())
        for i, c in enumerate(cases, 1):
            if (name, c["case_id"]) in done:
                continue
            x, _ = CaseDataset([str(Path(data_dir) / "images" / f"{c['case_id']}.npy")], False)[0]
            with torch.no_grad():
                prob = np.mean([to_native(predict_volume(m, x.to(dev)), c) for m in models], 0)
            ref = labels_to_regions(np.load(Path(data_dir) / "native_seg" / f"{c['case_id']}.npz")["seg"])
            pred = enforce_nesting(prob >= 0.5)
            sp = tuple(c.get("spacing", (1.0, 1.0, 1.0)))
            vox = float(np.prod(sp))
            base = {"model": name, "split": c["split"], "case_id": c["case_id"], "patient": c["patient"]}
            comps = [{**base, "region": reg, **row} for r, reg in enumerate(REGIONS)
                     for row in components(pred[r], ref[r], prob[r], vox)]
            if comps:
                pd.DataFrame(comps).to_csv(comp_csv, mode="a", header=not comp_csv.exists(), index=False)
            pd.DataFrame([{**base, **row} for row in score_et(pred[2], ref[2], sp)]).to_csv(
                score_csv, mode="a", header=not score_csv.exists(), index=False)
            if i % 20 == 0:
                print(f"{name} {i}/{len(cases)}", flush=True)
    return out


def summarise(out_dir: str) -> dict:
    out = Path(out_dir)
    comps, scores = pd.read_csv(out / "components.csv"), pd.read_csv(out / "size_filter_scores.csv")
    res = {"thresholds": list(SIZE_THRESHOLDS), "models": {}}
    for name in sorted(scores.model.unique()):
        r = {}
        for reg in REGIONS:
            c = comps[(comps.model == name) & (comps.split == "test") & (comps.region == reg)]
            fp, tp = c[c.false_positive], c[~c.false_positive]
            q = lambda s: [int(np.percentile(s, p)) for p in (25, 50, 75)] if len(s) else []
            r[reg] = {"false_positives": int(len(fp)), "true_components": int(len(tp)),
                      "fp_voxels_q25_median_q75": q(fp.voxels), "tp_voxels_q25_median_q75": q(tp.voxels),
                      **{f"fp_under_{t}_voxels": int((fp.voxels < t).sum()) for t in (10, 20, 50, 100)},
                      "fp_cases": int(fp.case_id.nunique()),
                      "fp_mean_prob_median": round(float(fp.mean_prob.median()), 3) if len(fp) else None,
                      "tp_mean_prob_median": round(float(tp.mean_prob.median()), 3) if len(tp) else None}
        s = scores[scores.model == name]
        val = s[s.split == "val"].groupby("threshold")[["lw_dice_ET", "dice_ET", "fp_lesions_ET"]].mean()
        best = int(val["lw_dice_ET"].idxmax())
        test = s[s.split == "test"]
        a = test[test.threshold == 0].sort_values("case_id")
        b = test[test.threshold == best].sort_values("case_id")
        r["size_filter_ET"] = {
            "validation_curve": val.round(4).reset_index().to_dict("records"), "chosen_threshold_voxels": best,
            "test_cases": int(len(a)),
            "test_lw_dice_ET_before_after": [round(float(a.lw_dice_ET.mean()), 4), round(float(b.lw_dice_ET.mean()), 4)],
            "test_lw_dice_ET_change": paired_bootstrap(a.lw_dice_ET.values, b.lw_dice_ET.values, a.patient.values),
            "test_dice_ET_change": paired_bootstrap(a.dice_ET.values, b.dice_ET.values, a.patient.values),
            "test_fp_lesions_ET_before_after": [int(a.fp_lesions_ET.sum()), int(b.fp_lesions_ET.sum())],
            "test_missed_ET_before_after": [int(a.missed_ET.sum()), int(b.missed_ET.sum())]}
        res["models"][name] = r
    if {"unet", "swinunetr"} <= set(res["models"]):
        res["between_models_lw_dice_ET"] = between_models(scores, {m: res["models"][m]["size_filter_ET"]
                                                                   ["chosen_threshold_voxels"] for m in res["models"]})
    (out / "fp_size_summary.json").write_text(json.dumps(res, indent=2))
    return res


def between_models(scores: pd.DataFrame, chosen: dict) -> dict:
    """Paired U-Net minus SwinUNETR lesion-wise ET Dice on the test cases, before and after each model's size filter
    (mean difference and patient-level bootstrap 95% CI)."""
    test = scores[scores.split == "test"]
    out = {}
    for label, thr in (("before_filter", {m: 0 for m in chosen}), ("after_filter", chosen)):
        u = test[(test.model == "unet") & (test.threshold == thr["unet"])].set_index("case_id")
        w = test[(test.model == "swinunetr") & (test.threshold == thr["swinunetr"])].set_index("case_id")
        ids = sorted(set(u.index) & set(w.index))
        out[label] = paired_bootstrap(w.loc[ids, "lw_dice_ET"].values, u.loc[ids, "lw_dice_ET"].values,
                                      u.loc[ids, "patient"].values)
    return out
