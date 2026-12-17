import numpy as np

from brats_seg.casefig import false_positive_mask, pick_case, pick_slices, render


def test_false_positive_mask_and_slices(tmp_path):
    ref = np.zeros((32, 32, 32), np.uint8); ref[10:16, 10:16, 10:16] = 1
    pred = ref.copy(); pred[25:27, 25:27, 25:27] = 1  # far away: false positive
    pred[16:17, 10:12, 10:12] = 1  # touching: not a false positive
    fp = false_positive_mask(pred, ref)
    assert fp.sum() == 8 and fp[25, 25, 25]
    s = pick_slices(ref, fp)
    assert len(s) == 3 and (25 in s or 26 in s)
    regs = np.stack([ref, ref, ref])
    render(np.random.default_rng(0).random((32, 32, 32)), regs, {"unet": regs, "swinunetr": np.stack([pred] * 3)},
           s, str(tmp_path / "f.png"))
    assert (tmp_path / "f.png").exists()


def test_pick_case_from_results():
    case = pick_case("results/analysis_per_case.csv")
    assert case.startswith("BraTS-GLI-")


def test_redraw_from_saved_arrays(tmp_path):
    import numpy as np
    from brats_seg.casefig import redraw
    n = 32
    x, y, z = np.mgrid[:n, :n, :n]
    r = np.sqrt((x - 16) ** 2 + (y - 16) ** 2 + (z - 16) ** 2)
    ref = np.stack([r < 8, r < 5, (r < 5) & (r > 3)])
    np.savez_compressed(tmp_path / "a.npz", img=np.random.default_rng(0).random((n, n, n)).astype(np.float32),
                        ref=ref, slices=np.array([14, 16]), pred_unet=ref, pred_swinunetr=ref)
    redraw(str(tmp_path / "a.npz"), str(tmp_path / "b.png"))
    assert (tmp_path / "b.png").exists() and (tmp_path / "b.pdf").exists()
