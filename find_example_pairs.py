#!/usr/bin/env python3
"""Find real "same words, different act" pairs that the non-lexical agent separates.

Input: the CSV written by experiment_timing_agent.py --dump-examples.
A good pair = two utterances with the same normalised text (e.g. "yeah"), different gold labels,
the SAME wrong-for-one ensemble label, and the final system (ensemble + agent) correct on both
(or: one fixed, the other kept correct). Pairs from the same meeting (ideally the same speaker)
are ranked first, then by how clearly the timing/loudness cues differ.

  python find_example_pairs.py --csv results/mrda_final_agent/examples.csv --split TEST --top 10
"""
import argparse

import numpy as np
import pandas as pd

CUES = ["overlap_frac_other", "other_ongoing_at_start", "other_still_at_end", "gap_own_last",
        "pause_other", "log_duration", "loudness_spkz"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--split", default="TEST", choices=["TEST", "LOMO_DEV"])
    ap.add_argument("--texts", nargs="+", default=["yeah", "yes", "okay", "right", "ok"])
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()

    d = pd.read_csv(a.csv)
    d = d[(d.split == a.split) & d.norm_text.isin(a.texts)].copy()
    d["duration"] = d.end - d.start
    fixed = d[d.fixed]
    kept = d[(d.final == d.gold) & (d.ensemble == d.gold)]
    print(f"{a.split}: {len(d)} target utterances with texts {a.texts}; fixed {len(fixed)}, "
          f"broken {int(d.broken.sum())}")
    print("\nFixed by the agent (gold <- ensemble), counts:")
    print(fixed.groupby(["norm_text", "gold", "ensemble"]).size().sort_values(ascending=False).head(12).to_string())

    pairs = []
    for _, f in fixed.iterrows():
        # partner: same text, different gold, ensemble label == partner gold == f's wrong ensemble label,
        # final correct (so the agent changed one and left the other)
        cand = kept[(kept.norm_text == f.norm_text) & (kept.gold == f.ensemble) & (kept.gold != f.gold)]
        if cand.empty:
            continue
        same_m = cand[cand.meeting == f.meeting]
        same_s = same_m[same_m.speaker == f.speaker]
        pool = same_s if not same_s.empty else (same_m if not same_m.empty else cand)
        # most contrasting cues (standardised over d)
        sd = d[CUES].std().replace(0, 1)
        diff = ((pool[CUES] - f[CUES].astype(float)) / sd).abs().sum(axis=1)
        j = diff.idxmax()
        g = pool.loc[j]
        pairs.append({"rank_key": (0 if not same_s.empty else 1 if not same_m.empty else 2, -diff[j]),
                      "fixed": f, "partner": g, "contrast": float(diff[j]),
                      "scope": "same speaker" if not same_s.empty else "same meeting" if not same_m.empty else "corpus"})
    pairs.sort(key=lambda p: p["rank_key"])
    print(f"\n{len(pairs)} candidate pairs; top {a.top}:")
    cols = ["id", "meeting", "speaker", "start", "duration", "text", "gold", "ensemble", "final"] + CUES
    for i, p in enumerate(pairs[:a.top], 1):
        print(f"\n--- pair {i} ({p['scope']}, cue contrast {p['contrast']:.1f}) ---")
        print(pd.DataFrame([p["fixed"][cols], p["partner"][cols]], index=["FIXED by agent", "kept correct"])
              .T.to_string())


if __name__ == "__main__":
    main()
