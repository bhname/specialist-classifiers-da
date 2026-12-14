#!/usr/bin/env python3
"""Gold vs ASR transcripts: does the prosody agent matter more when the words contain errors?

Reads two experiment_timing_agent.py runs that differ only in the transcripts (same utterances,
same text checkpoints, same agent recipe) and reports, per split (LOMO_DEV, TEST):

  systems         accuracy / macro-F1 of stage1, seeds (ensemble), +timing, +prosody, per condition
  within          agent vs seeds and prosody vs timing inside each condition (paired meeting bootstrap)
  degradation     ASR - gold for the seed ensemble and for the final system
  PRIMARY (DiD)   (final - seeds)_ASR - (final - seeds)_gold
                  Positive = the agent gains more with ASR text. CI from ONE whole-meeting bootstrap
                  shared by all four systems, so the pairing across conditions is kept.
  DiD timing      (prosody - timing)_ASR - (prosody - timing)_gold
  recovered       share of the ensemble's ASR loss that the agent wins back

  --pair NAME=GOLD_RUN,ASR_RUN   (repeatable; run dirs hold system_predictions.npz)
  --asr-report DIR               optional asr_transcribe.py report dir (WER is printed)

Example
  python experiment_asr_summary.py --pair mrda=results/mrda_asr/agents_gold,results/mrda_asr/agents_asr \
      --asr-report data/meetings_ICSI_asr_report --output results/mrda_asr/asr_summary.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

import experiment_mrda_oracle_gap_diagnostics as g

SEEDS, TIMING, FINAL = "ensemble", "ensemble+timing_agent", "ensemble+prosody_agent"
SHOW = (("stage1", "S1"), (SEEDS, "seeds"), (TIMING, "+timing"), (FINAL, "final"))


def linear_bootstrap(y, meetings, preds: Sequence[np.ndarray], coefs: Sequence[float], L: int,
                     samples: int, seed: int, level: float = 0.95) -> Dict[str, float]:
    """sum_k coef_k * metric(pred_k), for accuracy and macro-F1, with a whole-meeting bootstrap
    that resamples the same meetings for every prediction vector."""
    y = np.asarray(y, np.int64)
    uniq = sorted(set(np.asarray(meetings).tolist()))
    mi = np.asarray([uniq.index(m) for m in meetings])
    M = len(uniq)
    cms = []
    for p in preds:
        c = np.zeros((M, L * L))
        np.add.at(c, (mi, y * L + np.asarray(p, np.int64)), 1.0)
        cms.append(c)
    n_m = np.bincount(mi, minlength=M).astype(float)

    def stat(w):  # w: [B, M] meeting weights
        acc = sum(k * (w @ c[:, ::L + 1]).sum(1) / (w @ n_m) for k, c in zip(coefs, cms))
        mf1 = sum(k * g.macro_f1_from_confusions((w @ c).reshape(len(w), L, L)) for k, c in zip(coefs, cms))
        return acc, mf1

    a0, f0 = stat(np.ones((1, M)))
    out = {"delta_accuracy": float(a0[0]), "delta_macro_f1": float(f0[0])}
    if samples > 0 and M > 1:
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, M, size=(samples, M))
        w = np.zeros((samples, M))
        np.add.at(w, (np.repeat(np.arange(samples), M), draws.ravel()), 1.0)
        a, f = stat(w)
        lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
        for name, v in (("delta_accuracy", a), ("delta_macro_f1", f)):
            out[f"{name}_ci_low"], out[f"{name}_ci_high"] = float(np.percentile(v, lo)), float(np.percentile(v, hi))
            out[f"{name}_p_le_0"] = float(np.mean(v <= 0))
    return out


def fmt(r: Dict[str, float], key: str) -> str:
    s = f"{100 * r[key]:+.2f}"
    if f"{key}_ci_low" in r:
        lo, hi = 100 * r[f"{key}_ci_low"], 100 * r[f"{key}_ci_high"]
        s += f" [{lo:.2f}, {hi:.2f}]" + ("*" if lo > 0 or hi < 0 else "")
    return s


def main() -> None:
    global FINAL, TIMING, SHOW
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", action="append", required=True, help="NAME=GOLD_RUN,ASR_RUN")
    ap.add_argument("--asr-report", action="append", default=[], help="asr_transcribe.py report dir (repeatable).")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--final", default=FINAL, help="System treated as 'final', e.g. ensemble+wavlm_agent.")
    ap.add_argument("--timing", default=TIMING, help="Comparison agent for the second DiD, e.g. ensemble+prosody_agent.")
    ap.add_argument("--bootstrap-samples", type=int, default=1000)
    ap.add_argument("--bootstrap-seed", type=int, default=1729)
    args = ap.parse_args()
    FINAL, TIMING = args.final, args.timing
    SHOW = (("stage1", "S1"), (SEEDS, "seeds"), (TIMING, TIMING.split("+")[-1]), (FINAL, "final"))

    for rep in args.asr_report:
        f = Path(rep) / "summary.json"
        if f.exists():
            s = json.loads(f.read_text())
            print(f"ASR {s['dataset']} ({s['model']}): WER {100 * s['overall']['wer']:.1f}% "
                  f"(short <=3 words {100 * s['short_le3_words']['wer']:.1f}%, exact {100 * s['short_le3_words']['exact_match']:.1f}%; "
                  f"longer {100 * s['long_gt3_words']['wer']:.1f}%); empty outputs {s['empty_asr_output']}, "
                  f"missing {s['missing_audio_or_transcript']}")

    rows: List[Dict] = []
    B, S = args.bootstrap_samples, args.bootstrap_seed
    for spec in args.pair:
        name, dirs = spec.split("=", 1)
        gold_dir, asr_dir = [Path(d) for d in dirs.split(",")]
        zg = np.load(gold_dir / "system_predictions.npz", allow_pickle=False)
        za = np.load(asr_dir / "system_predictions.npz", allow_pickle=False)
        L = len(zg["labels"])
        ntarget = {}
        for cond, d in (("gold", gold_dir), ("asr", asr_dir)):
            cfgf = d / "timing_agent_config.json"
            if cfgf.exists():
                ntarget[cond] = json.loads(cfgf.read_text()).get("n_target", {})
        print(f"\n######## {name}: gold={gold_dir}  asr={asr_dir}")
        if ntarget:
            print("target utterances (short/ambiguous, defined on the transcript): "
                  + "; ".join(f"{c} {v}" for c, v in ntarget.items()))
        for split in ("LOMO_DEV", "TEST"):
            y, meet = zg[f"{split}__y"], zg[f"{split}__meetings"]
            ig, ia = zg[f"{split}__ids"], za[f"{split}__ids"]
            order = np.arange(len(ia))
            if not np.array_equal(ia, ig):   # same utterances in another order (e.g. VAD times): reorder by id
                pos = {u: k for k, u in enumerate(ia.tolist())}
                if len(pos) != len(ia) or set(pos) != set(ig.tolist()):
                    raise SystemExit(f"{name} {split}: gold and ASR runs hold different utterances; cannot pair.")
                order = np.asarray([pos[u] for u in ig.tolist()])
            if not np.array_equal(za[f"{split}__y"][order], y):
                raise SystemExit(f"{name} {split}: gold and ASR runs hold different labels; cannot pair.")
            P = {(c, s): (z[f"{split}__{s}"] if c == "gold" else z[f"{split}__{s}"][order])
                 for c, z in (("gold", zg), ("asr", za)) for s, _ in SHOW if f"{split}__{s}" in z.files}
            print(f"=== {split}")
            for c in ("gold", "asr"):
                line = []
                for s, lab in SHOW:
                    if (c, s) in P:
                        m = g.metrics(y, P[(c, s)], L)
                        rows.append({"corpus": name, "split": split, "kind": "system", "condition": c, "name": lab,
                                     "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})
                        line.append(f"{lab} {100 * m['accuracy']:.2f}/{100 * m['macro_f1']:.2f}")
                print(f"  {c:4s}  " + "   ".join(line))

            def add(label, terms):
                keys = [k for k, _ in terms]
                if not all(k in P for k in keys):
                    return
                r = linear_bootstrap(y, meet, [P[k] for k in keys], [c for _, c in terms], L, B, S)
                rows.append({"corpus": name, "split": split, "kind": "contrast", "name": label, **r})
                print(f"  {label:44s} dAcc {fmt(r, 'delta_accuracy')}   dMF1 {fmt(r, 'delta_macro_f1')}")

            for c in ("gold", "asr"):
                add(f"[{c}] agent vs seeds", [((c, FINAL), 1), ((c, SEEDS), -1)])
                add(f"[{c}] final vs {TIMING.split('+')[-1]}", [((c, FINAL), 1), ((c, TIMING), -1)])
            add("degradation: seeds ASR - gold", [(("asr", SEEDS), 1), (("gold", SEEDS), -1)])
            add("degradation: final ASR - gold", [(("asr", FINAL), 1), (("gold", FINAL), -1)])
            add("PRIMARY DiD: agent gain ASR - gold", [(("asr", FINAL), 1), (("asr", SEEDS), -1),
                                                       (("gold", FINAL), -1), (("gold", SEEDS), 1)])
            add(f"DiD: final-vs-{TIMING.split('+')[-1]} ASR - gold", [(("asr", FINAL), 1), (("asr", TIMING), -1),
                                                      (("gold", FINAL), -1), (("gold", TIMING), 1)])
            ks = [("asr", FINAL), ("asr", SEEDS), ("gold", SEEDS)]
            if all(k in P for k in ks):
                acc = {k: float(np.mean(P[k] == y)) for k in ks}
                loss = acc[("gold", SEEDS)] - acc[("asr", SEEDS)]
                if loss > 0:
                    rec = (acc[("asr", FINAL)] - acc[("asr", SEEDS)]) / loss
                    print(f"  agent recovers {100 * rec:.0f}% of the ensemble's ASR accuracy loss ({100 * loss:.2f} pp)")
    df = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\n(* = 95% CI excludes 0)  Saved {args.output}")


if __name__ == "__main__":
    main()
