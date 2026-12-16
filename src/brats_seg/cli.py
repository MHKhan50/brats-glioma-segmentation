"""Command line: download, preprocess, train, evaluate, analyse."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(prog="brats-seg")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download"); d.add_argument("--dest", required=True); d.add_argument("--entity", default="syn51514105")
    pr = sub.add_parser("preprocess"); pr.add_argument("--raw", required=True); pr.add_argument("--out", required=True)
    pr.add_argument("--size", type=int, default=128); pr.add_argument("--workers", type=int, default=4)
    pr.add_argument("--limit", type=int, default=None)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    t.add_argument("--model", choices=["unet", "swinunetr", "unet_md", "swinunetr_md"], required=True); t.add_argument("--seeds", default="0")
    t.add_argument("--epochs", type=int, default=100); t.add_argument("--batch-size", type=int, default=2)
    t.add_argument("--val-every", type=int, default=5); t.add_argument("--limit-steps", type=int, default=0)
    t.add_argument("--max-val-cases", type=int, default=0)
    e = sub.add_parser("evaluate"); e.add_argument("--data", required=True); e.add_argument("--runs", required=True)
    e.add_argument("--out", required=True); e.add_argument("--limit", type=int, default=0)
    a = sub.add_parser("analyse"); a.add_argument("--reports", required=True)
    pp = sub.add_parser("postprocess"); pp.add_argument("--data", required=True); pp.add_argument("--runs", required=True)
    pp.add_argument("--out", required=True); pp.add_argument("--limit", type=int, default=0)
    an = sub.add_parser("analysis"); an.add_argument("--data", required=True); an.add_argument("--runs", required=True)
    an.add_argument("--out", required=True); an.add_argument("--limit", type=int, default=0)
    fs = sub.add_parser("fpsize"); fs.add_argument("--data", required=True); fs.add_argument("--runs", required=True)
    fs.add_argument("--out", required=True); fs.add_argument("--limit", type=int, default=0)
    ms = sub.add_parser("missing"); ms.add_argument("--data", required=True); ms.add_argument("--runs", required=True)
    ms.add_argument("--out", required=True); ms.add_argument("--limit", type=int, default=0)
    ms.add_argument("--names", default="unet,swinunetr"); ms.add_argument("--seeds", default="0,1,2")
    cf = sub.add_parser("casefigure"); cf.add_argument("--data", required=True); cf.add_argument("--runs", required=True)
    cf.add_argument("--out", required=True); cf.add_argument("--per-case", default="results/analysis_per_case.csv")
    cf.add_argument("--case", default="")
    args = p.parse_args(argv)

    if args.cmd == "download":
        from .data import download_from_synapse
        root = download_from_synapse(args.dest, args.entity, os.environ.get("SYNAPSE_AUTH_TOKEN"))
        print((root / "download_manifest.json").read_text())
    elif args.cmd == "preprocess":
        from .data import preprocess_all
        df = preprocess_all(args.raw, args.out, args.size, args.workers, args.limit)
        print(df.groupby("split").agg(cases=("case_id", "size"), patients=("patient", "nunique")).to_string())
    elif args.cmd == "train":
        from .train import train_one
        for seed in [int(s) for s in args.seeds.split(",")]:
            if (Path(args.out) / f"{args.model}_s{seed}_meta.json").exists():
                print(f"{args.model} seed {seed}: already trained, skipping", flush=True)
                continue
            print(json.dumps(train_one(args.model, args.data, args.out, seed, args.epochs, args.batch_size,
                                       args.val_every, args.limit_steps, args.max_val_cases)), flush=True)
    elif args.cmd == "evaluate":
        from .evaluate import evaluate_models
        df = evaluate_models(args.data, args.runs, args.out, limit=args.limit)
        print(df.groupby(["model", "seed"])[[c for c in df.columns if c.startswith("dice_")]].mean().round(4).to_string())
    elif args.cmd == "postprocess":
        from .postprocess import run
        print(json.dumps(run(args.data, args.runs, args.out, limit=args.limit), indent=2))
    elif args.cmd == "analysis":
        import pandas as pd
        from .analysis import run as run_analysis
        csv = run_analysis(args.data, args.runs, args.out, limit=args.limit)
        df = pd.read_csv(csv)
        cols = [f"{k}_{r}" for k in ("dice", "lw_dice") for r in ("WT", "TC", "ET")]
        print(df[df.seed == "ensemble"].groupby(["model", "tta"])[cols].mean().round(4).to_string())
    elif args.cmd == "fpsize":
        from .fpsize import run as run_fp, summarise as sum_fp
        run_fp(args.data, args.runs, args.out, limit=args.limit)
        print(json.dumps(sum_fp(args.out), indent=2))
    elif args.cmd == "casefigure":
        from .casefig import run as run_case
        print(json.dumps(run_case(args.data, args.runs, args.out, args.per_case, args.case), indent=2))
    elif args.cmd == "missing":
        from .missing import markdown, run as run_missing, summarise
        csv = run_missing(args.data, args.runs, args.out, names=tuple(args.names.split(",")),
                          seeds=tuple(int(x) for x in args.seeds.split(",")), limit=args.limit)
        s_ = summarise(csv)
        (Path(args.out) / "missing_sequence_summary.json").write_text(json.dumps(s_, indent=2))
        (Path(args.out) / "missing_sequence_summary.md").write_text(markdown(s_))
        print(markdown(s_))
    elif args.cmd == "analyse":
        import pandas as pd
        from .evaluate import summarise, summary_markdown
        summary = summarise(pd.read_csv(Path(args.reports) / "test_per_case.csv"))
        (Path(args.reports) / "summary.json").write_text(json.dumps(summary, indent=2))
        md = summary_markdown(summary)
        (Path(args.reports) / "summary.md").write_text(md)
        print(md)


if __name__ == "__main__":
    main()
