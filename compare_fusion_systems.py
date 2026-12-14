#!/usr/bin/env python3
"""Paired comparison of systems from different experiment_timing_agent.py runs (late vs early fusion).

Each run writes <output-dir>/system_predictions.npz with the predictions of every system
(e.g. "stage1", "ensemble", "ensemble+prosody_agent") on LOMO_DEV and TEST. This script pairs
systems from two runs on the same utterances and reports accuracy / macro-F1 differences with the
same whole-meeting bootstrap as the other scripts.

  --system NAME=RUN_DIR:SYSTEM   (repeatable)  e.g. late=results/mrda_final_agents_acc:ensemble+prosody_agent
  --pair TREATMENT:CONTROL       (repeatable)  names from --system

Example (MRDA)
  python compare_fusion_systems.py --output results/mrda_early_vs_late.csv \
    --system stage1=results/mrda_final_agents_acc:stage1 \
    --system seeds=results/mrda_final_agents_acc:ensemble \
    --system late=results/mrda_final_agents_acc:ensemble+prosody_agent \
    --system early=results/mrda_early_fusion_agents:ensemble \
    --system early_late=results/mrda_early_fusion_agents:ensemble+prosody_agent \
    --pair early:seeds --pair late:early --pair early_late:early --pair early_late:late
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import experiment_mrda_oracle_gap_diagnostics as g


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", action="append", required=True)
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--bootstrap-samples", type=int, default=1000)
    ap.add_argument("--bootstrap-seed", type=int, default=1729)
    args = ap.parse_args()

    runs, systems = {}, {}
    for spec in args.system:
        name, rest = spec.split("=", 1)
        run_dir, sysname = rest.rsplit(":", 1)
        if run_dir not in runs:
            runs[run_dir] = np.load(Path(run_dir) / "system_predictions.npz", allow_pickle=False)
        systems[name] = (run_dir, sysname)
    ref = runs[next(iter(runs))]
    L = len(ref["labels"])
    rows = []
    for split in ("LOMO_DEV", "TEST"):
        y, meet, ids = ref[f"{split}__y"], ref[f"{split}__meetings"], ref[f"{split}__ids"]
        for rd, z in runs.items():
            if not np.array_equal(z[f"{split}__ids"], ids) or not np.array_equal(z[f"{split}__y"], y):
                raise SystemExit(f"{rd}: {split} utterances differ from the first run; cannot pair.")
        preds = {}
        for name, (rd, sysname) in systems.items():
            key = f"{split}__{sysname}"
            if key not in runs[rd].files:
                raise SystemExit(f"{rd} has no system '{sysname}' (available: "
                                 f"{sorted(k.split('__', 1)[1] for k in runs[rd].files if k.startswith(split + '__'))})")
            preds[name] = runs[rd][key]
            rows.append({"split": split, "kind": "system", "name": name, **g.metrics(y, preds[name], L)})
        for pr in args.pair:
            a, b = pr.split(":")
            bs = g.paired_meeting_bootstrap(y, preds[b], preds[a], meet, L, args.bootstrap_samples, args.bootstrap_seed)
            rows.append({"split": split, "kind": "contrast", "name": f"{a} - {b}", **bs})
    df = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    for split in ("LOMO_DEV", "TEST"):
        print(f"=== {split}")
        for _, r in df[(df.split == split) & (df.kind == "system")].iterrows():
            print(f"  {r['name']:12s} acc {100*r.accuracy:.2f}  macro-F1 {100*r.macro_f1:.2f}")
        for _, r in df[(df.split == split) & (df.kind == "contrast")].iterrows():
            print(f"  {r['name']:24s} dAcc {100*r.delta_accuracy:+.2f} [{100*r.delta_accuracy_ci_low:.2f}, "
                  f"{100*r.delta_accuracy_ci_high:.2f}]  dMF1 {100*r.delta_macro_f1:+.2f} "
                  f"[{100*r.delta_macro_f1_ci_low:.2f}, {100*r.delta_macro_f1_ci_high:.2f}]")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
