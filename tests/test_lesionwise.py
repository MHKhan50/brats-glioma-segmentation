import numpy as np

from brats_seg.lesionwise import MISSED_HD95, lesion_scores


def _cube(shape, lo, size):
    m = np.zeros(shape, bool)
    m[tuple(slice(a, a + size) for a in lo)] = True
    return m


def test_perfect_prediction():
    ref = _cube((40, 40, 40), (5, 5, 5), 6)
    s = lesion_scores(ref, ref)
    assert s == {"lw_dice": 1.0, "lw_hd95": 0.0, "lesions": 1, "false_positives": 0, "missed": 0}


def test_both_empty():
    z = np.zeros((10, 10, 10), bool)
    assert lesion_scores(z, z)["lw_dice"] == 1.0


def test_false_positive_halves_the_score():
    ref = _cube((40, 40, 40), (5, 5, 5), 6)
    pred = ref | _cube((40, 40, 40), (25, 25, 25), 5)
    s = lesion_scores(pred, ref)
    assert s["false_positives"] == 1 and np.isclose(s["lw_dice"], 0.5)
    assert np.isclose(s["lw_hd95"], MISSED_HD95 / 2)


def test_missed_lesion_and_small_lesions_ignored():
    shape = (60, 60, 60)
    big1, big2 = _cube(shape, (5, 5, 5), 6), _cube(shape, (30, 30, 30), 6)
    tiny = _cube(shape, (50, 50, 50), 3)  # 27 voxels < 50: not a lesion
    s = lesion_scores(big1, big1 | big2 | tiny)
    assert s["lesions"] == 2 and s["missed"] == 1 and np.isclose(s["lw_dice"], 0.5)


def test_prediction_near_lesion_is_matched_not_false_positive():
    ref = _cube((40, 40, 40), (10, 10, 10), 6)
    near = _cube((40, 40, 40), (10, 10, 18), 6)  # 2 voxels away: inside the 3-voxel dilation, so matched
    s = lesion_scores(near, ref)
    assert s["false_positives"] == 0 and s["missed"] == 0 and s["lw_dice"] == 0.0
    far = _cube((40, 40, 40), (10, 10, 25), 6)   # 9 voxels away: a false positive, and the lesion is missed
    s = lesion_scores(far, ref)
    assert s["false_positives"] == 1 and s["missed"] == 1
