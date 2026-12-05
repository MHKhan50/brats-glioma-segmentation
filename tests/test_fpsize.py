import numpy as np
import pandas as pd

from brats_seg.fpsize import components, remove_small, score_et, summarise
from brats_seg.lesionwise import lesion_scores


def vol():
    ref = np.zeros((40, 40, 40), bool)
    ref[5:15, 5:15, 5:15] = True                      # one 1000-voxel lesion
    pred = np.zeros_like(ref)
    pred[6:15, 6:15, 6:15] = True                     # true detection
    pred[36, 36, 36] = True                           # 1-voxel speck, far away
    pred[25:30, 25:30, 25:30] = True                  # 125-voxel false lesion
    return pred, ref


def test_components_match_lesionwise_counts():
    pred, ref = vol()
    comps = components(pred, ref, pred.astype(float) * 0.9)
    fp = [c for c in comps if c["false_positive"]]
    assert len(comps) == 3 and sorted(c["voxels"] for c in fp) == [1, 125]
    assert lesion_scores(pred, ref)["false_positives"] == len(fp)


def test_remove_small_and_scores():
    pred, ref = vol()
    assert remove_small(pred, 2).sum() == pred.sum() - 1
    rows = {r["threshold"]: r for r in score_et(pred, ref, (1, 1, 1), thresholds=(0, 10, 200))}
    assert rows[0]["fp_lesions_ET"] == 2 and rows[10]["fp_lesions_ET"] == 1 and rows[200]["fp_lesions_ET"] == 0
    assert rows[200]["lw_dice_ET"] > rows[10]["lw_dice_ET"] > rows[0]["lw_dice_ET"]
    assert rows[200]["missed_ET"] == 0


def test_summarise(tmp_path):
    comp = pd.DataFrame([{"model": "m", "split": "test", "case_id": f"c{i}", "patient": f"p{i}", "region": r,
                          "voxels": v, "mm3": v, "false_positive": fp, "mean_prob": 0.6, "max_prob": 0.8}
                         for i in range(4) for r in ("WT", "TC", "ET") for v, fp in ((5, True), (900, False))])
    comp.to_csv(tmp_path / "components.csv", index=False)
    rows = []
    for split in ("val", "test"):
        for i in range(4):
            for t in (0, 10, 20, 50, 100, 200, 500):
                rows.append({"model": "m", "split": split, "case_id": f"c{i}", "patient": f"p{i}", "threshold": t,
                             "lw_dice_ET": 0.5 if t < 10 else 0.9, "lw_hd95_ET": 1, "fp_lesions_ET": 1 if t < 10 else 0,
                             "missed_ET": 0, "dice_ET": 0.8})
    pd.DataFrame(rows).to_csv(tmp_path / "size_filter_scores.csv", index=False)
    s = summarise(str(tmp_path))["models"]["m"]
    assert s["ET"]["fp_under_10_voxels"] == 4 and s["size_filter_ET"]["chosen_threshold_voxels"] == 10
    assert s["size_filter_ET"]["test_lw_dice_ET_change"][0] == 0.4
