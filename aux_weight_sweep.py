#!/usr/bin/env python3
"""Auxiliary-loss weight sweep for the equal-strength pre-task agents (reviewer 2, item "untuned designs").

Each agent = RoBERTa-large, Stage-1 recipe, loss = CE(DA) + lambda * CE(aux), aux in {TM, CF}
(experiment_capability_finetune.py). lambda = 0 is the matched no-auxiliary control (mtplain, same code
path), lambda = 0.25 is the paper's setting (existing cap_<task>_h45 runs).

Reported per task and lambda, on DEV and TEST:
  member    agent_s vs mtplain_s, averaged over the available seeds s, ONE shared whole-meeting bootstrap
            (= the paper's seed-matched contrast); per-seed deltas; error Jaccard with the control
            (task diversity vs seed diversity: the paper's argument)
  set       uniform log-prob average of the agents (all seeds) in place of the mtplain members
            (+ the base model when --stage1-npz is given), paired whole-meeting bootstrap; only when
            every requested seed exists for both sets
  aux       auxiliary-task accuracy on DEV/TEST and the selected epoch (the auxiliary task was learned)
  DEV-selected lambda: the lambda with the best DEV member delta (accuracy), evaluated once on TEST.

Run from dialogue_act_memory/:
  python aux_weight_sweep.py --data-path data/meetings_ICSI --candidates results/mrda_oracle_gap/candidates \
      --tasks tm cf --weights 0 0.1 0.25 0.5 1.0 --seeds 42 44 46 --stage1-npz <stage1 npz> \
      --output-dir results/mrda_aux_weight_sweep
  AMI: add --base-module experiment_ami_roberta_cascades --data-path data/meetings_all
"""
from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import experiment_mrda_oracle_gap_diagnostics as g

EVAL = ("DEV", "TEST")


def condition(task: str, w: float, h: int) -> str:
    if w == 0:
        return f"mtplain_h{h}"
    if abs(w - 0.25) < 1e-12:
        return f"cap_{task}_h{h}"                         # the paper's runs
    return f"cap_{task}_w{str(w).replace('.', 'p')}_h{h}"


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def ci(r: Dict, key: str) -> str:
    if f"{key}_ci_low" not in r:
        return f"{100 * r[key]:+.2f}"
    lo, hi = r[f"{key}_ci_low"], r[f"{key}_ci_high"]
    return f"{100 * r[key]:+.2f}{'*' if lo > 0 or hi < 0 else ''} [{100 * lo:.2f}, {100 * hi:.2f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-path", type=Path, default=Path("data/meetings_ICSI"))
    ap.add_argument("--base-module", default=g.BASE_MODULE, help="read by the helper module from sys.argv")
    ap.add_argument("--base-args", default="")
    ap.add_argument("--history-size", type=int, default=45)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", default=["tm", "cf"])
    ap.add_argument("--weights", nargs="+", type=float, default=[0.0, 0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 44, 46])
    ap.add_argument("--stage1-npz", type=Path, default=None, help="Base model logits: set level = base + 3 members.")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--bootstrap-samples", type=int, default=1000)
    ap.add_argument("--bootstrap-seed", type=int, default=1729)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    B, BS = a.bootstrap_samples, a.bootstrap_seed

    splits, labels, _ = g.load_examples(a.data_path, a.history_size, True, shlex.split(a.base_args))
    L = len(labels)
    l2i = {x: i for i, x in enumerate(labels)}
    ids = {s: [e.unique_id for e in splits[s]] for s in EVAL}
    y = {s: np.asarray([l2i[e.label] for e in splits[s]]) for s in EVAL}
    meet = {s: np.asarray([e.meeting_id for e in splits[s]]) for s in EVAL}

    def load(path: Path) -> Optional[Dict[str, np.ndarray]]:
        if not path.exists():
            return None
        d = g.load_split_npz(path)
        return {s: log_softmax(g.align(d[s][0], d[s][1], ids[s], str(path))) for s in EVAL}

    s1 = load(g.resolve_npz(a.stage1_npz)) if a.stage1_npz else None
    weights = sorted(set([0.0] + a.weights))
    lp: Dict[tuple, Dict[str, np.ndarray]] = {}
    info_rows, missing = [], []
    for t in a.tasks:
        for w in weights:
            cond = condition(t, w, a.history_size)
            for sd in a.seeds:
                key = (t if w else "plain", w, sd)
                if key in lp:
                    continue
                run = a.candidates / cond / f"seed_{sd}"
                x = load(run / "predictions.npz")
                if x is None:
                    missing.append(str(run))
                    continue
                lp[key] = x
                meta = json.loads((run / "complete.json").read_text()) if (run / "complete.json").exists() else {}
                row = {"task": t if w else "none", "lambda": w, "seed": sd, "condition": cond,
                       "best_epoch": meta.get("best_epoch"),
                       "DEV_aux_acc": meta.get("DEV_aux_accuracy"), "TEST_aux_acc": meta.get("TEST_aux_accuracy")}
                for s in EVAL:
                    m = g.metrics(y[s], x[s].argmax(1), L)
                    row[f"{s}_acc"], row[f"{s}_mf1"] = round(100 * m["accuracy"], 2), round(100 * m["macro_f1"], 2)
                info_rows.append(row)
    if missing:
        print("Not found (train first or adjust --weights/--seeds):\n  " + "\n  ".join(sorted(set(missing))))

    member_rows, set_rows = [], []
    for t in a.tasks:
        for w in weights:
            if w == 0:
                continue
            seeds = [sd for sd in a.seeds if (t, w, sd) in lp and ("plain", 0.0, sd) in lp]
            if not seeds:
                continue
            for s in EVAL:
                pairs = [(lp[(t, w, sd)][s].argmax(1), lp[("plain", 0.0, sd)][s].argmax(1)) for sd in seeds]
                r = g.paired_group_bootstrap(y[s], pairs, meet[s], L, B, BS)
                member_rows.append({"task": t, "lambda": w, "split": s, "seeds": " ".join(map(str, seeds)),
                                    "dAcc_vs_plain": ci(r, "mean_delta_accuracy"),
                                    "dMF1_vs_plain": ci(r, "mean_delta_macro_f1"),
                                    "per_seed_dAcc": r["per_pair_delta_accuracy"],
                                    "error_jaccard_vs_plain": round(r["mean_pair_error_jaccard"], 3),
                                    "_dacc": r["mean_delta_accuracy"]})
            if len(seeds) == len(a.seeds) and len(seeds) >= 2:
                for s in EVAL:
                    base = [s1[s]] if s1 is not None else []
                    agents = np.mean(base + [lp[(t, w, sd)][s] for sd in seeds], 0).argmax(1)
                    plain = np.mean(base + [lp[("plain", 0.0, sd)][s] for sd in seeds], 0).argmax(1)
                    r = g.paired_meeting_bootstrap(y[s], plain, agents, meet[s], L, B, BS)
                    ma, mp = g.metrics(y[s], agents, L), g.metrics(y[s], plain, L)
                    set_rows.append({"task": t, "lambda": w, "split": s, "with_base": s1 is not None,
                                     "agents_acc": round(100 * ma["accuracy"], 2), "plain_acc": round(100 * mp["accuracy"], 2),
                                     "dAcc": ci(r, "delta_accuracy"), "dMF1": ci(r, "delta_macro_f1")})
    # seed-noise reference: plain seed vs plain seed (same spirit as the paper's seed_noise group)
    noise = []
    ps = [sd for sd in a.seeds if ("plain", 0.0, sd) in lp]
    if len(ps) >= 2:
        for s in EVAL:
            pairs = [(lp[("plain", 0.0, b_)][s].argmax(1), lp[("plain", 0.0, a_)][s].argmax(1))
                     for i, a_ in enumerate(ps) for b_ in ps[i + 1:]]
            r = g.paired_group_bootstrap(y[s], pairs, meet[s], L, 0, BS)
            noise.append({"split": s, "plain_pairs": len(pairs), "error_jaccard_seed_vs_seed": round(r["mean_pair_error_jaccard"], 3),
                          "per_pair_dAcc": r["per_pair_delta_accuracy"]})

    info, mem, st = pd.DataFrame(info_rows), pd.DataFrame(member_rows), pd.DataFrame(set_rows)
    info.to_csv(a.output_dir / "members.csv", index=False)
    mem.drop(columns="_dacc", errors="ignore").to_csv(a.output_dir / "member_contrasts.csv", index=False)
    st.to_csv(a.output_dir / "set_contrasts.csv", index=False)
    pd.DataFrame(noise).to_csv(a.output_dir / "seed_noise.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
    print("\n== Members (accuracy / macro-F1 in %, auxiliary accuracy, selected epoch) ==")
    print(info.to_string(index=False) if not info.empty else "none")
    print("\n== Seed-matched member contrasts: agent(lambda) vs mtplain, seed-averaged, pp [95% CI] ==")
    print(mem.drop(columns="_dacc").to_string(index=False) if not mem.empty else "none")
    if not mem.empty:
        print("\n== lambda selected on DEV (best member dAcc), then TEST once ==")
        for t in mem.task.unique():
            d = mem[(mem.task == t) & (mem.split == "DEV")]
            wbest = float(d.loc[d._dacc.idxmax(), "lambda"])
            tr = mem[(mem.task == t) & (mem.split == "TEST") & (mem["lambda"] == wbest)]
            print(f"  {t}: lambda* = {wbest:g}  TEST dAcc {tr.dAcc_vs_plain.iloc[0]}  dMF1 {tr.dMF1_vs_plain.iloc[0]}")
    print("\n== Set level: agents in place of the mtplain members (uniform log-prob average) ==")
    print(st.to_string(index=False) if not st.empty else "needs every --seeds run for a task/lambda")
    print("\n== Seed-noise reference (mtplain vs mtplain) ==")
    print(pd.DataFrame(noise).to_string(index=False) if noise else "needs >= 2 mtplain seeds")
    print(f"\nSaved to {a.output_dir}")


if __name__ == "__main__":
    main()
