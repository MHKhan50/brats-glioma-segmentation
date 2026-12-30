# Brain-tumour segmentation on BraTS-GLI: 3D U-Net vs SwinUNETR

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24713525.svg)](https://doi.org/10.5281/zenodo.24713525)

Version `0.2.0` · Research software, not a medical device.

Adult glioma segmentation on multi-parametric MRI from the **BraTS 2023 adult glioma (BraTS-GLI)** training cohort: four co-registered sequences per case (T1, T1 with contrast, T2, T2-FLAIR) and expert labels for the non-enhancing tumour core, the surrounding FLAIR hyperintensity and the enhancing tumour. Two architectures are compared under one protocol:

- **3D U-Net**: MONAI `DynUNet` in the nnU-Net style (residual blocks, instance norm, filters 32 to 320).
- **SwinUNETR**: Swin-transformer encoder with a convolutional decoder (feature size 24, gradient checkpointing).

What makes the comparison trustworthy:

- **Patient-level split** (70/10/20 of patients, seed 0): different timepoints of one patient never fall in two splits.
- **Evaluation in the original image space**: predictions are resampled back to each case's brain box and native grid before scoring, so Dice and HD95 are comparable to published BraTS numbers.
- **Three regions** with the BraTS conventions: whole tumour (WT), tumour core (TC), enhancing tumour (ET); HD95 = 373.13 when exactly one of prediction and reference is empty.
- **Three seeds per model**, seed ensembles, 95% bootstrap intervals over patients, and the paired SwinUNETR minus U-Net difference.
- **Voxel calibration** (expected calibration error inside the brain box) next to Dice.

## Results (test set: 252 cases, 227 patients, seed ensembles)

![Dice by model, the size filter, and missing sequences](figures/segmentation_results.png)

| | Dice WT / TC / ET | Lesion-wise Dice WT / TC / ET | False-positive ET lesions | Seconds per case, one model |
|---|---|---|---|---|
| U-Net | 0.930 / 0.904 / 0.858 | 0.699 / 0.800 / 0.732 | 129 | 0.43 |
| SwinUNETR | 0.929 / 0.903 / 0.855 | 0.681 / 0.787 / 0.715 | 228 | 0.99 |
| U-Net + 8-flip TTA | 0.930 / 0.904 / 0.858 | 0.696 / 0.805 / 0.728 | 123 | 3.5 |
| SwinUNETR + 8-flip TTA | 0.931 / 0.906 / 0.857 | 0.702 / 0.803 / 0.729 | 208 | 7.9 |

- **Voxel Dice: equivalent** within ±0.01 in all three regions, with and without TTA (two one-sided tests, patient bootstrap).
- **Lesion-wise: U-Net ahead without TTA** (ET −0.017 for SwinUNETR, 95% CI −0.035 to −0.0001), driven by SwinUNETR's extra false-positive components, present in every seed.
- **TTA helps only SwinUNETR** (lesion-wise +0.014 to +0.022) and closes the gap; the U-Net is unchanged by TTA and is cheaper to train (126 vs 218 min) and run.

### v0.4: how big are the false-positive lesions, and does a size filter help?

The lesion-wise gap comes from false-positive enhancing-tumour (ET) components. Notebook 07 measures every predicted
component and tests a minimum-size filter whose threshold is chosen on the validation cases only (T = 50 voxels for
both models), then applied once to the 252 test cases.

| Model | False-positive ET lesions (cases) | Size of false positives, voxels (q25 / median / q75) | Size of true lesions | False positives under 10 / 20 / 50 / 100 voxels |
|---|---|---|---|---|
| U-Net | 129 (42) | 3 / 13 / 54 | 10 / 994 / 16,635 | 59 / 78 / 95 / 108 |
| SwinUNETR | 228 (50) | 2 / 9 / 32 | 19 / 1,431 / 17,320 | 117 / 149 / 183 / 200 |

| Size filter, T = 50 voxels | Lesion-wise ET Dice, before → after (change, 95% CI) | Voxel ET Dice change (95% CI) | False positives | Missed ET lesions |
|---|---|---|---|---|
| U-Net | 0.732 → 0.769 (+0.037, 0.020 to 0.053) | +0.004 (−0.001 to +0.013) | 129 → 34 | 21 → 29 |
| SwinUNETR | 0.715 → 0.759 (+0.044, 0.028 to 0.059) | −0.000 (−0.001 to +0.000) | 228 → 45 | 23 → 29 |

- **The false positives are tiny.** Their median size is 9-13 voxels against about 1,000-1,400 for real lesions, and
  about 80% of SwinUNETR's are under 50 voxels.
- **A size filter chosen on validation removes 74-80% of them** and raises lesion-wise ET Dice by about four points for
  both models, with no change in voxel Dice.
- **It has a price:** six to eight more small true lesions are missed. For tracking small enhancing lesions over time,
  that trade-off has to be set by clinicians, not by the metric.
- After filtering, the two architectures are close again on lesion-wise Dice (0.769 against 0.759): most of
  SwinUNETR's lesion-wise deficit was removable post-processing noise, not missed tumour.

Raw notebook output: `results/kaggle-2026-12-06-fpsize/notebook_output.txt`.

### v0.5: what happens when one MRI sequence is missing?

In clinics one of the four sequences is often missing or unusable. Notebook 08 runs the trained three-seed ensembles
on the 252 test cases with each sequence in turn replaced by the brain mean (zero after z-scoring), with no
retraining. The table below shows the U-Net; SwinUNETR follows the same pattern.

| Input to the U-Net | Dice WT | Dice TC | Dice ET | Lesion-wise ET Dice | Change in ET Dice [95% CI] |
|---|---|---|---|---|---|
| All four sequences | 0.930 | 0.904 | 0.858 | 0.732 | |
| No T1 (native) | 0.919 | 0.883 | 0.830 | 0.679 | −0.027 [−0.040, −0.018] |
| No T2 | 0.907 | 0.875 | 0.844 | 0.692 | −0.014 [−0.024, −0.001] |
| No FLAIR | **0.580** | 0.811 | 0.784 | 0.644 | −0.074 [−0.089, −0.051] |
| No T1 post-contrast | 0.888 | **0.252** | **0.024** | 0.027 | **−0.834** [−0.866, −0.788] |

SwinUNETR without contrast: ET Dice 0.045 (−0.810); without FLAIR: WT Dice 0.641. The full table for both models is
in `results/missing_sequence/notebook_output.txt`.

- **Without the contrast scan, the enhancing tumour disappears.** Both models lose almost all of their ET Dice and
  about two thirds of their tumour-core Dice. This is not a weakness of either network. Enhancement is defined by
  contrast uptake, so no other sequence carries that information.
- **Without FLAIR, the whole-tumour outline suffers.** WT Dice falls by about 0.3, because the oedema around the
  tumour is seen mainly on FLAIR.
- **Native T1 and T2 matter little.** Losing either costs 0.01-0.03 Dice in every region.
- **The two architectures fail in the same way.** The transformer's larger receptive field does not help it recover a
  missing sequence. A model meant for routine use without contrast would have to be trained with sequences dropped at
  random (modality dropout) and validated on real non-contrast scans.

The models were trained with all four sequences, so this measures robustness as deployed, not the best achievable
with three sequences.

### v0.6: training with modality dropout fixes most of it

The same 3D U-Net was retrained (three seeds, 60 epochs, identical settings) with **modality dropout**: in half of the
training crops, one random sequence is replaced by the brain mean. It was then given the same missing-sequence test
(notebook 09; `results/modality_dropout/`). The table shows the 252 test cases, three-seed ensemble; Dice, with v0.5
(trained on all four sequences) → v0.6 (modality dropout).

| Input | Dice WT | Dice TC | Dice ET | Lesion-wise ET Dice |
|---|---|---|---|---|
| All four sequences | 0.930 → 0.929 | 0.904 → 0.903 | 0.858 → 0.856 | 0.732 → 0.729 |
| No T1 (native) | 0.919 → 0.926 | 0.883 → 0.891 | 0.830 → 0.847 | 0.679 → 0.715 |
| No T2 | 0.907 → 0.918 | 0.875 → 0.896 | 0.844 → 0.853 | 0.692 → 0.721 |
| No FLAIR | **0.580 → 0.866** | 0.811 → 0.883 | 0.784 → 0.843 | 0.644 → 0.699 |
| No T1 post-contrast | 0.888 → 0.913 | **0.252 → 0.703** | **0.024 → 0.547** | 0.027 → 0.427 |

- **Nothing is lost when all four sequences are present.** Every Dice is within 0.003 of the original model.
- **Without FLAIR the model now works.** Whole-tumour Dice rises from 0.58 to 0.87.
- **Without contrast it recovers about two thirds of the gap.** Enhancing-tumour Dice rises from 0.02 to 0.55, and
  tumour core from 0.25 to 0.70. The gap that remains is the information that only contrast carries: enhancing tumour
  is defined by contrast uptake.
- **For deployment:** a model trained this way degrades gracefully instead of collapsing. Without contrast its
  enhancing-tumour output is still much weaker and should be flagged as such.

Per-case scores: `results/analysis_per_case.csv`. Every number and figure in the paper: `python scripts/paper_stats.py`.
The lesion-wise metric is a re-implementation of the BraTS 2023 definition, not the official container.

### Example case

Test case BraTS-GLI-01505-000, chosen by a fixed rule (`src/brats_seg/casefig.py`): both models segment the tumour
well (voxel ET Dice 0.89 and 0.82), but SwinUNETR adds small enhancing components that touch no reference lesion
(red outlines), which is what the lesion-wise metric penalises.

![Example case: reference, U-Net and SwinUNETR](results/case_figure/case_figure.png)

## Paper

*Equal in Voxels, Not in Lesions: A Paired Comparison of a 3D U-Net and SwinUNETR on BraTS 2023 Adult Glioma*, preprint, December 2026: [doi:10.5281/zenodo.24720800](https://doi.org/10.5281/zenodo.24720800) (PDF also in `paper/main.pdf`).

## Data access and governance

The data are **not redistributed** here. Each user needs their own Synapse account with access to BraTS-GLI (`syn51514105`), a personal access token, and must follow the BraTS data-use terms and cite the papers listed on the challenge page. On Kaggle the token is stored as the secret `SYNAPSE_AUTH_TOKEN`; the preprocessed arrays stay in a private notebook output. See `docs/DATA.md`.

## Run on Kaggle

1. **"BraTS-GLI Download and Preprocess (CPU)"**: import `notebooks/01_brats_preprocess_cpu.ipynb`; CPU, Internet on, secret attached. About 1.5–2 hours; output about 13 GB.
2. **"BraTS-GLI 3D U-Net vs SwinUNETR (GPU)"**: import `notebooks/02_brats_train_gpu.ipynb`; GPU T4 x2; add the output of notebook 1 as input. Each session trains the seeds named in the training cell; finished seeds are restored from attached earlier outputs and skipped.
3. **"BraTS-GLI Release Trained Weights"**: import `notebooks/05_release_weights.ipynb`; CPU, Internet on; add the output of notebook 2 as input. Checks and strips the six checkpoints, writes `config.json` and the model card (`hf/README.md`), and uploads them to Hugging Face if the secret `HF_TOKEN` is set. No images are read or written.

## Run locally

```bash
python -m pip install -e ".[train,dev]"
pytest -q
export SYNAPSE_AUTH_TOKEN=...            # never commit it
brats-seg download --dest raw
brats-seg preprocess --raw raw --out prep
brats-seg train --data prep --out runs --model unet --seeds 0,1,2 --epochs 60 --batch-size 4 --val-every 10
brats-seg evaluate --data prep --runs runs --out reports
brats-seg analyse --reports reports
```

## Roadmap

| Version | Scope |
|---|---|
| 0.1 | Data pipeline, patient-level split, both models, native-space evaluation |
| **0.2** | Three seeds per model, ensembles, lesion-wise metrics, flip TTA, cost, paper (this release) |
| 0.3 | Robustness: missing sequences and other BraTS cohorts (meningioma, metastases, paediatric) |
| 0.5 | Missing-sequence test of the trained models (`missing` command, notebook 08): done, see v0.5 above |
| 0.6 | U-Net trained with modality dropout (`--model unet_md`, notebook 09), then the same missing-sequence test: done, see v0.6 above |
| 1.0 | Paper, released weights on Hugging Face and a browser viewer for MRI slices with the predicted regions |

## Datasets, models and demos

- Model (Hugging Face): <https://huggingface.co/MHkhan50/brats-glioma-unet-swinunetr>

## Licence

Code: MIT. BraTS data: their own terms; not included.

## Limitations

- **Lesion-wise metric re-implemented.** The official BraTS evaluation container was not run. The implementation follows the published definition (50-voxel minimum lesion, 3-voxel dilation for matching, Dice 0 and HD95 374 for misses and false positives) but does not size-filter predicted components; removing small predicted components raises both models' lesion-wise scores and narrows the gap to a difference that is no longer statistically clear. Both models are scored with the same code on the same predictions.
- **Resolution and budget.** Images are resampled to 128³ inside the brain box, below native resolution, and trained for 60 epochs on one GPU type. Absolute scores are below challenge-winning systems with larger budgets and ensembles; the conclusions concern this matched protocol.
- **One split, one dataset.** One patient-level split of the public training cohort; no external test set and no other tumour types. Hyperparameters other than the learning rate were shared, not tuned per model, and SwinUNETR used feature size 24.
- **Post-processing.** The main comparison uses raw thresholded outputs. The only post-processing tested is one ET size filter, chosen on validation cases and applied once; it removes most false positives but raises missed ET lesions (23 to 29 for SwinUNETR, 21 to 29 for the U-Net).
- **Not a medical device.** Research software; no clinical claims.

## Citation

```bibtex
@misc{hussain2026equal,
  author    = {Hussain, Muzammal},
  title     = {{Equal in Voxels, Not in Lesions: A Paired Comparison of a 3D U-Net and SwinUNETR on BraTS 2023 Adult Glioma}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24720800},
  note      = {Preprint}
}

@software{hussain2026brats,
  author    = {Hussain, Muzammal},
  title     = {{Brain-tumour segmentation on BraTS-GLI: 3D U-Net vs SwinUNETR}},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v0.2.0},
  doi       = {10.5281/zenodo.24713525},
  url       = {https://doi.org/10.5281/zenodo.24713525}
}
```

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
