"""Robustness to a missing MRI sequence (v0.5).

At test time one of the four input sequences (T1, T1 with contrast, T2, FLAIR) is removed, as happens when a scan is
skipped, corrupted or acquired with a different protocol. The trained models are not retrained: the missing channel is
filled with the brain mean (0 after the per-sequence z-scoring used in training), the simplest and most common fallback.
Each model's three-seed ensemble is scored on the 252 test cases with all sequences and with each one missing:
voxel Dice for whole tumour (WT), tumour core (TC) and enhancing tumour (ET), and lesion-wise ET Dice. Changes against
the full input come with patient-level bootstrap intervals."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import MODALITIES
from .lesionwise import lesion_scores
from .metrics import dice
from .postprocess import paired_bootstrap
from .regions import REGIONS, enforce_nesting, labels_to_regions

CONDITIONS = ("full",) + tuple(f"no_{m}" for m in MODALITIES)


def drop_channel(x, condition: str):
    """Return a copy of x (channels first) with the named sequence set to 0 (the brain mean after z-scoring)."""
    if condition == "full":
        return x
    i = MODALITIES.index(condition[3:])
    y = x.clone() if hasattr(x, "clone") else np.array(x, copy=True)
    y[i] = 0
    return y


def score_case(prob: np.ndarray, ref: np.ndarray, spacing) -> dict:
    pred = enforce_nesting(prob >= 0.5)
    out = {f"dice_{r}": dice(pred[k], ref[k]) for k, r in enumerate(REGIONS)}
    lw = lesion_scores(pred[2], ref[2], spacing)
    out.update(lw_dice_ET=lw["lw_dice"], fp_lesions_ET=lw["false_positives"], missed_ET=lw["missed"])
    return out


def run(data_dir: str, run_dir: str, out_dir: str, names=("unet", "swinunetr"), seeds=(0, 1, 2), limit: int = 0) -> Path:
    import torch

    from .evaluate import to_native
    from .train import CaseDataset, build_model, predict_volume
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    csv = out / "missing_sequence_scores.csv"
    done = set()
    if csv.exists():
        old = pd.read_csv(csv)
        done = set(zip(old["model"], old["case_id"]))
    cases = [c for c in json.loads((Path(data_dir) / "cases.json").read_text()) if c["split"] == "test"]
    if limit:
        cases = cases[:limit]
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
            ref = labels_to_regions(np.load(Path(data_dir) / "native_seg" / f"{c['case_id']}.npz")["seg"])
            sp = tuple(c.get("spacing", (1.0, 1.0, 1.0)))
            rows = []
            for cond in CONDITIONS:
                xc = drop_channel(x, cond).to(dev)
                with torch.no_grad():
                    prob = np.mean([to_native(predict_volume(m, xc), c) for m in models], 0)
                rows.append({"model": name, "case_id": c["case_id"], "patient": c["patient"], "condition": cond,
                             **score_case(prob, ref, sp)})
            pd.DataFrame(rows).to_csv(csv, mode="a", header=not csv.exists(), index=False)
            if i % 20 == 0:
                print(f"{name} {i}/{len(cases)}", flush=True)
    return csv


def summarise(csv: str) -> dict:
    df = pd.read_csv(csv)
    out = {}
    for name, g in df.groupby("model"):
        full = g[g.condition == "full"].set_index("case_id")
        res = {}
        for cond in CONDITIONS:
            h = g[g.condition == cond].set_index("case_id").loc[full.index]
            r = {"cases": int(len(h))}
            for k in ("dice_WT", "dice_TC", "dice_ET", "lw_dice_ET"):
                r[k] = round(float(h[k].mean()), 4)
                if cond != "full":
                    r[k + "_change"] = paired_bootstrap(full[k].values, h[k].values, full["patient"].values)
            r["fp_lesions_ET"] = int(h["fp_lesions_ET"].sum()); r["missed_ET"] = int(h["missed_ET"].sum())
            res[cond] = r
        out[name] = res
    return out


def markdown(s: dict) -> str:
    L = ["| Model | Input | Dice WT | Dice TC | Dice ET | Lesion-wise ET Dice | Change in ET Dice [95% CI] |",
         "|---|---|---|---|---|---|---|"]
    for name, res in s.items():
        for cond, r in res.items():
            ch = r.get("dice_ET_change")
            L.append(f"| {name} | {cond} | {r['dice_WT']:.3f} | {r['dice_TC']:.3f} | {r['dice_ET']:.3f} | "
                     f"{r['lw_dice_ET']:.3f} | {'' if ch is None else f'{ch[0]:+.3f} [{ch[1]:+.3f}, {ch[2]:+.3f}]'} |")
    return "\n".join(L) + "\n"
