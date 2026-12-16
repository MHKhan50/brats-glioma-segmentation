"""Every number and figure in paper/main.tex, recomputed from results/analysis_per_case.csv and results/cost.json.

Usage: python scripts/paper_stats.py  (writes results/paper_numbers.json and paper/fig_*.pdf)
Intervals are percentile bootstraps over patients (all timepoints of a resampled patient enter together), 10,000
resamples, seed 0. Equivalence: two one-sided tests at alpha = 0.05, i.e. the 90% interval inside +/- margin.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REG = ("WT", "TC", "ET")
N_BOOT, MARGIN = 10_000, 0.01
BLUE, YELLOW, RED, GREEN = "#1F4E9C", "#E3A800", "#C8102E", "#5FA65A"


def boot_mean(values: np.ndarray, patients: np.ndarray, seed: int = 0) -> np.ndarray:
    """Bootstrap distribution of the case mean, resampling patients."""
    codes, inv = np.unique(patients, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(codes))
    counts = np.bincount(inv, minlength=len(codes)).astype(float)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(codes), np.full(len(codes), 1 / len(codes)), size=N_BOOT)
    return (w @ sums) / (w @ counts)


def ci(dist, level=95):
    a = (100 - level) / 2
    return [float(np.percentile(dist, a)), float(np.percentile(dist, 100 - a))]


def summary(v, p):
    d = boot_mean(v, p)
    return {"mean": float(v.mean()), "ci95": ci(d)}


def paired(a, b, p):
    d = boot_mean(a - b, p)
    lo90, hi90 = ci(d, 90)
    return {"diff": float((a - b).mean()), "ci95": ci(d), "ci90": [lo90, hi90],
            "equivalent": bool(lo90 > -MARGIN and hi90 < MARGIN)}


def main():
    df = pd.read_csv(ROOT / "results" / "analysis_per_case.csv", dtype={"patient": str, "seed": str})
    cost = json.loads((ROOT / "results" / "cost.json").read_text())
    out = {"cases": int(df.case_id.nunique()), "patients": int(df.patient.nunique()), "n_boot": N_BOOT, "margin": MARGIN}

    def sel(model, seed, tta):
        g = df[(df.model == model) & (df.seed == seed) & (df.tta == tta)].sort_values("case_id")
        assert len(g) == out["cases"], (model, seed, tta, len(g))
        return g

    models = ("unet", "swinunetr")
    # per-seed variability (no TTA), ensemble with intervals (no TTA and TTA)
    for m in models:
        rec = out.setdefault(m, {})
        for t in (0, 1):
            seeds = pd.concat([sel(m, s, t) for s in "012"]).groupby("seed")
            cols = [f"{k}_{r}" for k in ("dice", "hd95", "lw_dice", "lw_hd95") for r in REG]
            sm = seeds[cols].mean()
            rec[f"seeds_tta{t}"] = {c: {"mean": float(sm[c].mean()), "sd": float(sm[c].std(ddof=1)),
                                       "per_seed": sm[c].round(4).tolist()} for c in cols}
            e = sel(m, "ensemble", t)
            rec[f"ens_tta{t}"] = {c: summary(e[c].to_numpy(float), e.patient.to_numpy()) for c in cols}
            for r in REG:
                rec[f"ens_tta{t}"][f"fp_lesions_{r}"] = int(e[f"fp_lesions_{r}"].sum())
                rec[f"ens_tta{t}"][f"missed_{r}"] = int(e[f"missed_{r}"].sum())
                rec[f"ens_tta{t}"][f"cases_with_fp_{r}"] = int((e[f"fp_lesions_{r}"] > 0).sum())
                rec[f"ens_tta{t}"][f"lesions_{r}"] = int(e[f"lesions_{r}"].sum())
                rec[f"ens_tta{t}"][f"ref_empty_{r}"] = int((e[f"vol_ref_{r}"] == 0).sum())
            for s in "012":
                g = sel(m, s, t)
                rec.setdefault(f"seed_fp_tta{t}", {})[s] = {r: int(g[f"fp_lesions_{r}"].sum()) for r in REG}
        # TTA effect on the ensemble, paired by case
        a, b = sel(m, "ensemble", 1), sel(m, "ensemble", 0)
        rec["tta_effect"] = {f"{k}_{r}": paired(a[f"{k}_{r}"].to_numpy(float), b[f"{k}_{r}"].to_numpy(float),
                                                a.patient.to_numpy())
                             for k in ("dice", "lw_dice", "hd95", "lw_hd95") for r in REG}
        secs = df[(df.model == m) & (df.seed != "ensemble") & (df.tta == 0)]["seconds_8_flips"]
        rec["cost"] = {"parameters": cost[m]["parameters"], "train_minutes": cost[m]["train_minutes"],
                       "train_minutes_mean": float(np.mean(list(cost[m]["train_minutes"].values()))),
                       "seconds_8_flips_mean": float(secs.mean()), "seconds_per_pass": float(secs.mean() / 8)}
    # SwinUNETR minus U-Net, ensembles, paired by case
    for t in (0, 1):
        s, u = sel("swinunetr", "ensemble", t), sel("unet", "ensemble", t)
        assert (s.case_id.to_numpy() == u.case_id.to_numpy()).all()
        out[f"swin_minus_unet_tta{t}"] = {f"{k}_{r}": paired(s[f"{k}_{r}"].to_numpy(float), u[f"{k}_{r}"].to_numpy(float),
                                                             s.patient.to_numpy())
                                          for k in ("dice", "lw_dice", "hd95", "lw_hd95") for r in REG}
    (ROOT / "results" / "paper_numbers.json").write_text(json.dumps(out, indent=1))
    figures(out)
    return out


def figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9.5, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: paired differences with the equivalence band
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
    for ax, (k, title) in zip(axes, (("dice", "Voxel Dice"), ("lw_dice", "Lesion-wise Dice"))):
        ax.axvspan(-MARGIN, MARGIN, color=GREEN, alpha=0.18, lw=0)
        ax.axvline(0, color="0.4", lw=0.6)
        for j, r in enumerate(REG):
            for t, col, off, lab in ((0, BLUE, -0.12, "no TTA"), (1, RED, 0.12, "8-flip TTA")):
                d = out[f"swin_minus_unet_tta{t}"][f"{k}_{r}"]
                y = j + off
                ax.plot(d["ci95"], [y, y], color=col, lw=1.0)
                ax.plot(d["ci90"], [y, y], color=col, lw=2.6)
                ax.plot(d["diff"], y, "o", color=col, ms=4, mec="white", mew=0.6,
                        label=lab if (j == 0 and k == "dice") else None)
        ax.set_yticks(range(3), REG)
        ax.set_title(title, fontsize=10); ax.set_xlabel("SwinUNETR $-$ U-Net (ensembles)")
        ax.grid(axis="x", color="0.9", lw=0.5)
    axes[0].invert_yaxis()  # shared y axis: invert once, WT on top
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(ROOT / "paper" / "fig_differences.pdf"); plt.close(fig)

    # Figure 2: false-positive lesions per region, ensembles, without and with TTA
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    x = np.arange(3); w = 0.2
    bars = (("unet", 0, BLUE, "U-Net"), ("unet", 1, GREEN, "U-Net + TTA"),
            ("swinunetr", 0, YELLOW, "SwinUNETR"), ("swinunetr", 1, RED, "SwinUNETR + TTA"))
    for i, (m, t, col, lab) in enumerate(bars):
        v = [out[m][f"ens_tta{t}"][f"fp_lesions_{r}"] for r in REG]
        ax.bar(x + (i - 1.5) * w, v, w * 0.92, color=col, label=lab)
    ax.set_xticks(x, REG); ax.set_ylabel("False-positive lesions (252 cases)")
    ax.legend(frameon=False, fontsize=8.5); ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(ROOT / "paper" / "fig_false_positives.pdf"); plt.close(fig)


if __name__ == "__main__":
    o = main()
    print(json.dumps({k: o[k] for k in ("cases", "patients")}))
