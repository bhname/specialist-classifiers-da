#!/usr/bin/env python3
"""Mean +- sd over seeds of the re-run offline baselines (BiLSTM-CRF, Turn Modeling, Speaker Graph).

Reads offline_baseline_summary.csv from one folder per seed and handles both column styles:
  AMI : SB_accuracy, SB_macro_f1, SC_accuracy, SC_macro_f1
  MRDA: dev_accuracy, dev_macro_f1, test_accuracy, test_macro_f1   (macro-F1 over ALL classes, not *_present)

  --run CORPUS:SEED=DIR   (repeatable)   e.g. ami:42=results/ami_offline_speaker_baselines
  --ours CORPUS=ACC,SD,MF1,SD            our 3-seed RoBERTa means for the comparison (TEST)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ALIASES = {"dev_acc": ("SB_accuracy", "dev_accuracy"), "dev_mf1": ("SB_macro_f1", "dev_macro_f1"),
           "test_acc": ("SC_accuracy", "test_accuracy"), "test_mf1": ("SC_macro_f1", "test_macro_f1")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--ours", action="append", default=[])
    ap.add_argument("--output", type=Path, default=Path("results/offline_baselines_seed_spread.csv"))
    args = ap.parse_args()

    rows = []
    for spec in args.run:
        key, d = spec.split("=", 1)
        corpus, seed = key.split(":")
        f = Path(d) / "offline_baseline_summary.csv"
        if not f.exists():
            print(f"MISSING {f}")
            continue
        df = pd.read_csv(f)
        for _, r in df.iterrows():
            row = {"corpus": corpus, "seed": int(seed), "condition": r["condition"]}
            for k, names in ALIASES.items():
                col = next((c for c in names if c in df.columns), None)
                row[k] = 100 * float(r[col]) if col else np.nan
            rows.append(row)
    per = pd.DataFrame(rows)
    if per.empty:
        raise SystemExit("no runs found")
    pd.set_option("display.width", 200)
    print("=== Per seed (%) ===")
    print(per.sort_values(["corpus", "condition", "seed"]).round(2).to_string(index=False))

    agg = per.groupby(["corpus", "condition"]).agg(
        n=("seed", "count"), seeds=("seed", lambda s: " ".join(map(str, sorted(s)))),
        dev_acc=("dev_acc", "mean"), dev_mf1=("dev_mf1", "mean"),
        test_acc=("test_acc", "mean"), test_acc_sd=("test_acc", "std"),
        test_mf1=("test_mf1", "mean"), test_mf1_sd=("test_mf1", "std")).reset_index()
    print("\n=== Mean +- sd over seeds, TEST (%) ===")
    for _, r in agg.iterrows():
        print(f"{r.corpus:5s} {r.condition:26s} n={r.n} ({r.seeds})  acc {r.test_acc:.2f} +- {r.test_acc_sd:.2f}   "
              f"MF1 {r.test_mf1:.2f} +- {r.test_mf1_sd:.2f}")

    for spec in args.ours:
        corpus, vals = spec.split("=", 1)
        acc, acc_sd, mf1, mf1_sd = map(float, vals.split(","))
        sub = agg[agg.corpus == corpus]
        if sub.empty:
            continue
        best_acc = sub.loc[sub.test_acc.idxmax()]
        best_mf1 = sub.loc[sub.test_mf1.idxmax()]
        pooled_acc = np.sqrt((acc_sd ** 2 + best_acc.test_acc_sd ** 2) / 2)
        pooled_mf1 = np.sqrt((mf1_sd ** 2 + best_mf1.test_mf1_sd ** 2) / 2)
        print(f"\n[{corpus}] ours {acc:.2f}+-{acc_sd:.2f} / {mf1:.2f}+-{mf1_sd:.2f}")
        print(f"  vs best baseline accuracy ({best_acc.condition}): {acc - best_acc.test_acc:+.2f} pp "
              f"({(acc - best_acc.test_acc) / pooled_acc:+.1f} pooled sd)")
        print(f"  vs best baseline macro-F1 ({best_mf1.condition}): {mf1 - best_mf1.test_mf1:+.2f} pp "
              f"({(mf1 - best_mf1.test_mf1) / pooled_mf1:+.1f} pooled sd)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    per.to_csv(args.output.with_name(args.output.stem + "_per_seed.csv"), index=False)
    agg.to_csv(args.output, index=False)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
