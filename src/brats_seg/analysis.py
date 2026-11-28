"""v0.3 analysis run: per seed and seed ensemble, with and without flip test-time augmentation (TTA), on the test
cases. Scores per region: Dice and HD95 (as before) and BraTS 2023 lesion-wise Dice and HD95. Also records the
inference time per case and the parameter count of each model, for the cost comparison.

Rows are appended to a CSV after every case, so a stopped Kaggle session resumes where it stopped.
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .lesionwise import lesion_scores
from .metrics import dice, hd95
from .regions import REGIONS, enforce_nesting, labels_to_regions

FLIPS = [axes for k in range(4) for axes in itertools.combinations((1, 2, 3), k)]  # 8 mirrorings of (C, D, H, W)


def predict_tta(model, x):
    """Mean of the sigmoid probabilities over the 8 mirrorings; also returns the plain (unflipped) prediction."""
    import torch

    from .train import predict_volume
    plain, total = None, None
    for axes in FLIPS:
        xi = torch.flip(x, axes) if axes else x
        p = predict_volume(model, xi)
        p = torch.flip(p, axes) if axes else p
        if plain is None:
            plain = p
        total = p if total is None else total + p
    return plain, total / len(FLIPS)


def score(prob: np.ndarray, ref: np.ndarray, case: dict) -> dict:
    pred = enforce_nesting(prob >= 0.5)
    sp = tuple(case.get("spacing", (1.0, 1.0, 1.0)))
    row = {}
    for r, reg in enumerate(REGIONS):
        row[f"dice_{reg}"] = dice(pred[r], ref[r])
        row[f"hd95_{reg}"] = hd95(pred[r], ref[r], sp)
        lw = lesion_scores(pred[r], ref[r], sp)
        row.update({f"lw_dice_{reg}": lw["lw_dice"], f"lw_hd95_{reg}": lw["lw_hd95"], f"lesions_{reg}": lw["lesions"],
                    f"fp_lesions_{reg}": lw["false_positives"], f"missed_{reg}": lw["missed"]})
        row[f"vol_pred_{reg}"], row[f"vol_ref_{reg}"] = int(pred[r].sum()), int(ref[r].sum())
    return row


def run(data_dir: str, run_dir: str, out_dir: str, names=("unet", "swinunetr"), seeds=(0, 1, 2), limit: int = 0) -> Path:
    import torch

    from .evaluate import to_native
    from .train import CaseDataset, build_model
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    csv = out / "analysis_per_case.csv"
    done = set()
    if csv.exists():
        old = pd.read_csv(csv)
        done = set(zip(old["model"], old["case_id"]))
    cases = [c for c in json.loads((Path(data_dir) / "cases.json").read_text()) if c["split"] == "test"]
    cases = cases[:limit] if limit else cases
    cost = {}
    for name in names:
        models = []
        for s in seeds:
            ck = Path(run_dir) / f"{name}_s{s}_best.pt"
            m = build_model(name)
            m.load_state_dict(torch.load(ck, map_location="cpu")["state_dict"])
            models.append((s, m.to(dev).eval()))
            meta = Path(run_dir) / f"{name}_s{s}_meta.json"
            if meta.exists():
                cost.setdefault(name, {}).setdefault("train_minutes", {})[str(s)] = json.loads(meta.read_text())["minutes"]
        cost.setdefault(name, {})["parameters"] = int(sum(p.numel() for p in models[0][1].parameters()))
        for i, c in enumerate(cases, 1):
            if (name, c["case_id"]) in done:
                continue
            x, _ = CaseDataset([str(Path(data_dir) / "images" / f"{c['case_id']}.npy")], False)[0]
            x = x.to(dev)
            ref = labels_to_regions(np.load(Path(data_dir) / "native_seg" / f"{c['case_id']}.npz")["seg"])
            plains, ttas, rows = [], [], []
            for s, m in models:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                plain, tta = predict_tta(m, x)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                secs = time.time() - t0
                plain, tta = to_native(plain, c), to_native(tta, c)
                plains.append(plain); ttas.append(tta)
                for flag, p in ((0, plain), (1, tta)):
                    rows.append({"model": name, "seed": str(s), "tta": flag, "case_id": c["case_id"],
                                 "patient": c["patient"], "seconds_8_flips": round(secs, 2), **score(p, ref, c)})
            for flag, ps in ((0, plains), (1, ttas)):
                rows.append({"model": name, "seed": "ensemble", "tta": flag, "case_id": c["case_id"],
                             "patient": c["patient"], **score(np.mean(ps, 0), ref, c)})
            pd.DataFrame(rows).to_csv(csv, mode="a", header=not csv.exists(), index=False)
            if i % 10 == 0:
                print(f"{name} {i}/{len(cases)}", flush=True)
    (out / "cost.json").write_text(json.dumps(cost, indent=2))
    return csv
