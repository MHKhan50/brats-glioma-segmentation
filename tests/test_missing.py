import pytest
import numpy as np
import pandas as pd

from brats_seg.missing import CONDITIONS, drop_channel, markdown, summarise


def test_conditions_and_drop():
    assert CONDITIONS == ("full", "no_t1n", "no_t1c", "no_t2w", "no_t2f")
    x = np.ones((4, 3, 3, 3), np.float32)
    y = drop_channel(x, "no_t1c")
    assert y[1].sum() == 0 and y[0].sum() == 27 and x[1].sum() == 27   # copy, original untouched
    assert drop_channel(x, "full") is x


def test_summary(tmp_path):
    rows = []
    for case, pat in (("a", "1"), ("b", "2"), ("c", "3")):
        for cond in CONDITIONS:
            d = 0.9 if cond != "no_t1c" else 0.5
            rows.append({"model": "unet", "case_id": case, "patient": pat, "condition": cond, "dice_WT": 0.9,
                         "dice_TC": 0.8, "dice_ET": d, "lw_dice_ET": d, "fp_lesions_ET": 0, "missed_ET": 0})
    p = tmp_path / "s.csv"; pd.DataFrame(rows).to_csv(p, index=False)
    s = summarise(str(p))["unet"]
    assert s["no_t1c"]["dice_ET_change"][0] == -0.4 and s["no_t2w"]["dice_ET_change"][0] == 0.0
    assert "no_t1c" in markdown({"unet": s})


def test_modality_dropout_zeroes_one_channel(tmp_path):
    pytest.importorskip("torch")  # training extra; CI installs only the light dependencies
    import numpy as np
    from brats_seg.train import CaseDataset, build_model
    arr = np.zeros((5, 128, 128, 128), np.uint8); arr[:4] = 200; arr[4, 60:70, 60:70, 60:70] = 1
    f = tmp_path / "c.npy"; np.save(f, arr)
    ds = CaseDataset([str(f)] * 40, True, seed=0, modality_dropout=1.0)
    zeros = [int((abs(ds[i][0].numpy().reshape(4, -1)).max(1) == 0).sum()) for i in range(5)]
    assert all(z == 1 for z in zeros)
    assert type(build_model("unet_md")).__name__ == type(build_model("unet")).__name__
