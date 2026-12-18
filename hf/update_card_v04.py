"""Add the size-filter result and the example case to the model card MHkhan50/brats-glioma-unet-swinunetr.

    python3 hf/update_card_v04.py            # dry run
    python3 hf/update_card_v04.py --apply    # upload (needs `hf auth login`)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cardtool import update_card  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO = "MHkhan50/brats-glioma-unet-swinunetr"
FIG = ROOT / "results" / "case_figure" / "case_figure.png"

SECTION = """## Small false positives and a size filter

The lesion-wise gap between the models comes from small false-positive enhancing-tumour (ET) components. Their median
size is 13 voxels for the U-Net and 9 for SwinUNETR, against about 1,000 to 1,400 for real lesions. A minimum-size
filter of 50 voxels, chosen on the validation cases only and applied once to the 252 test cases:

| Seed ensemble | Lesion-wise ET Dice, before → after (95% CI of change) | False-positive ET lesions | Missed ET lesions |
|---|---|---|---|
| U-Net | 0.732 → 0.769 (+0.020 to +0.053) | 129 → 34 | 21 → 29 |
| SwinUNETR | 0.715 → 0.759 (+0.028 to +0.059) | 228 → 45 | 23 → 29 |

Voxel Dice does not change. After filtering, the U-Net's lesion-wise ET lead falls from 0.017 to 0.011 (95% CI −0.003
to +0.025), no longer statistically clear. The filter costs six to eight more missed small lesions, a trade-off for
clinicians to set, not for the metric.

![Example case: reference, U-Net and SwinUNETR](figures/case_figure.png)

Example test case BraTS-GLI-01505-000, chosen by a fixed rule: both models outline the tumour well (voxel ET Dice
0.89 and 0.82), but SwinUNETR adds small enhancing components that touch no reference lesion (red outlines)."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    update_card(REPO, "model", [("size-filter", SECTION, "## Input and use")],
                [(FIG, "figures/case_figure.png")], "Size filter and example case (paper v2, code v0.3.1)", a.apply)


if __name__ == "__main__":
    main()
