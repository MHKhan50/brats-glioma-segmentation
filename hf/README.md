---
license: cc-by-nc-4.0
library_name: monai
pipeline_tag: image-segmentation
tags:
- medical-imaging
- brain-tumor
- glioma
- segmentation
- brats
- mri
- 3d
- swinunetr
- unet
- research-only
---

# BraTS 2023 adult glioma: 3D U-Net and SwinUNETR (3 seeds each)

The six checkpoints behind the paper *Equal in Voxels, Not in Lesions: A Paired Comparison of a 3D U-Net and SwinUNETR on BraTS 2023 Adult Glioma* ([doi:10.5281/zenodo.24720800](https://doi.org/10.5281/zenodo.24720800)). Both models segment the three nested BraTS regions, whole tumour (WT), tumour core (TC) and enhancing tumour (ET), from four MRI sequences.

**Research use only. Not a medical device.** Trained on BraTS 2023 adult glioma (BraTS-GLI) data, which are not included here and must be obtained from Synapse under the BraTS data-use terms. The weights are released under CC BY-NC 4.0 for non-commercial research.

Code, training and the full evaluation: [github.com/MHKhan50/brats-glioma-segmentation](https://github.com/MHKhan50/brats-glioma-segmentation) (software: [doi:10.5281/zenodo.24713525](https://doi.org/10.5281/zenodo.24713525)).

## Files

| File | Model | Parameters |
|---|---|---|
| `unet_seed0.pt`, `unet_seed1.pt`, `unet_seed2.pt` | MONAI `DynUNet` (residual blocks, filters 32–320, 6 levels, instance norm) | 31.4 M |
| `swinunetr_seed0.pt`, `swinunetr_seed1.pt`, `swinunetr_seed2.pt` | MONAI `SwinUNETR` (feature size 24) | 15.7 M |
| `config.json` | Architecture settings, input definition, best epoch per checkpoint, training minutes | |

Each `.pt` holds `{"state_dict": ...}` (float32, CPU) and loads with `torch.load(..., weights_only=True)`. The paper's main results use the mean of the three seeds' probabilities (seed ensemble).

## Results (test set: 252 cases from 227 held-out patients, seed ensembles)

| | Dice WT / TC / ET | Lesion-wise Dice WT / TC / ET | False-positive ET lesions |
|---|---|---|---|
| U-Net | 0.930 / 0.904 / 0.858 | 0.699 / 0.800 / 0.732 | 129 |
| SwinUNETR | 0.929 / 0.903 / 0.855 | 0.681 / 0.787 / 0.715 | 228 |

Voxel Dice is equivalent within ±0.01 in all regions; lesion-wise, the U-Net is ahead on ET without test-time flips (−0.017, 95% CI −0.035 to −0.0001), because SwinUNETR adds more spurious enhancing components. Training time per seed on one T4: about 126 min (U-Net) vs 218 min (SwinUNETR). The lesion-wise metric is a re-implementation of the BraTS 2023 definition, not the official container.

<!-- size-filter -->
## Small false positives and a size filter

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
0.89 and 0.82), but SwinUNETR adds small enhancing components that touch no reference lesion (red outlines).
<!-- /size-filter -->

## Input and use

Input: 4 channels in the order `t1n, t1c, t2w, t2f` (BraTS 2023 naming), each cropped to the brain's bounding box (2-voxel margin), resampled to 128³, z-scored inside the brain and clipped to [−4, 6] SD, exactly as `brats_seg.data.preprocess_arrays`. Output: 3 logits per voxel (WT, TC, ET); apply a sigmoid, threshold at 0.5, then enforce ET ⊂ TC ⊂ WT. Inference uses a 96³ sliding window with 50% overlap and Gaussian blending.

```python
# pip install "git+https://github.com/MHKhan50/brats-glioma-segmentation.git"
import torch
from huggingface_hub import hf_hub_download
from brats_seg.train import build_model, predict_volume

repo = "MHkhan50/brats-glioma-unet-swinunetr"
models = []
for s in (0, 1, 2):
    m = build_model("unet")                       # or "swinunetr"
    m.load_state_dict(torch.load(hf_hub_download(repo, f"unet_seed{s}.pt"), weights_only=True)["state_dict"])
    models.append(m.eval())

# x: float tensor (4, 128, 128, 128), preprocessed as above (brats_seg.data)
prob = torch.stack([predict_volume(m, x) for m in models]).mean(0)    # (3, 128, 128, 128): WT, TC, ET
```

`brats_seg.evaluate.to_native` maps the probabilities back to the original image grid.

## Training

BraTS 2023 GLI training cohort, split 70 / 10 / 20 by patient (seed 0), so no patient's timepoints fall into two splits. Region-based training (sigmoid; Dice + BCE), random 96³ crops with flips and intensity jitter, AdamW with a cosine schedule, mixed precision, 60 epochs; the checkpoint with the best validation Dice is kept. Kaggle, 2 × Tesla T4.

## Limitations

- One public dataset (adult glioma, multi-site, already skull-stripped and co-registered). Performance on other scanners, protocols, tumour types or raw clinical scans is unknown.
- Inputs at 128³ after cropping lose fine detail; small enhancing lesions are the hardest case for both models.
- Not validated for any clinical use.

## Citation

```bibtex
@misc{hussain2026brats,
  author    = {Hussain, Muzammal},
  title     = {{Equal in Voxels, Not in Lesions: A Paired Comparison of a 3D U-Net and SwinUNETR on BraTS 2023 Adult Glioma}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24720800},
  url       = {https://doi.org/10.5281/zenodo.24720800}
}
```

Please also cite the BraTS 2023 data papers listed on the challenge page on Synapse.
