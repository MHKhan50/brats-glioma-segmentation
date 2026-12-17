# Changelog

## 0.3.1 — 2026-12-17

- Paired U-Net minus SwinUNETR lesion-wise ET Dice before and after the size filter (`between_models` in `fpsize.py`):
  +0.017 [0.001, 0.032] before, +0.011 [-0.003, 0.025] after, so the gap is no longer statistically clear after the
  filter. Per-case scores and components added to `results/kaggle-2026-12-06-fpsize/`.
- Paper: size-filter wording, missed lesions after the filter (23 to 29, 21 to 29), updated post-processing
  limitation, case-figure counts in both spaces and the case's TC Dice.
- CI: matplotlib in the dev extra; the torch-only test is skipped without the training extra.

## 0.3.0 — 2026-12-16

- Size of false-positive lesions and a component-size filter (`fpsize.py`, `notebooks/07_brats_fp_size_gpu.ipynb`;
  run log in `results/kaggle-2026-12-06-fpsize/`): with a 50-voxel filter chosen on validation the lesion-wise ET gap
  narrows from 0.017 to 0.011 but keeps its sign.
- Missing-sequence and modality-dropout experiments (`missing.py`, notebooks 08 and 09).
- Example test case (`casefig.py`, `brats-seg casefigure`, `notebooks/10_brats_case_figure_gpu.ipynb`; results in
  `results/case_figure/`), chosen by a fixed rule from the per-case results.
- Paper: false positives per seed and their concentration in the worst cases, size-filter sensitivity analysis,
  example case figure, larger figure fonts, references for the optimiser and the bootstrap, cross-references.

## 0.2.0 — 2026-12-01

- Paper (`paper/`): voxel vs lesion-wise comparison, equivalence tests, TTA effect, cost.
- `scripts/paper_stats.py` recomputes every number and figure from `results/analysis_per_case.csv` and `results/cost.json` (patient bootstrap, 10,000 resamples).
- Results committed: per-case scores (no images) and training cost.

- `brats-seg analysis`: on the test cases, per seed and seed ensemble, with and without flip test-time augmentation
  (8 mirrorings): Dice, HD95, BraTS 2023 lesion-wise Dice and HD95 (`lesionwise.py`, re-implemented: 26-connected
  lesions, lesions under 50 voxels dropped, 3-voxel dilation for matching, 374 for missed and false-positive
  lesions), false-positive lesion counts, inference time per case and parameter count. Resumes from a partial CSV.
- Notebook `04_brats_analysis_gpu.ipynb` (inference only, about 6 to 7 hours on a T4).


- `brats-seg postprocess`: enhancing-tumour volume rule (Isensee et al., 2018), threshold chosen on validation per ensemble, test scored once, with a paired patient-level bootstrap.
- Notebook `03_brats_postprocess_gpu.ipynb` (inference only, about 4 to 5 hours on a T4).


- Training saves a checkpoint after every epoch (model, optimiser, scheduler, scaler, history) and resumes from it when a session stops; finished runs are skipped. Two data-loading workers instead of four, to lower memory use. The GPU notebook restores checkpoints from its own earlier output and tests resuming in the smoke step.

## 0.1.0 — 2026-11-21
- BraTS-GLI pipeline: Synapse download with manifest, case discovery, patient-level split, brain cropping, 128³ resampling and uint8 storage.
- Models: 3D U-Net (MONAI DynUNet) and SwinUNETR; region-based training with Dice + BCE, random 96³ crops, AMP, multi-GPU.
- Evaluation in native space: Dice, HD95 and voxel ECE per region; seed ensembles; patient-level bootstrap intervals; paired model difference.
- Kaggle notebooks for preprocessing (CPU) and training (GPU) with resumable seeds; tests and CI.
