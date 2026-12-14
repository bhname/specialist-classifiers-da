#!/usr/bin/env python3
"""Summarise the robustness checks of run_robustness_checks.sh.

1. Target-threshold sensitivity: n target utterances, prosody agent vs seed ensemble and
   PRIMARY prosody vs timing (LOMO-DEV / TEST, delta accuracy with 95% CI) per variant.
2. Fusion-weight stability: distribution of the per-meeting LOMO weights and the DEV->TEST weight.
3. Speaker normalisation coverage: share of target utterances without a speaker z-score.
4. Raw vs speaker-normalised loudness: ablation contrasts + direct paired bootstrap spkz vs raw.
5. Meeting-level sign-flip permutation test (exact up to 2^20 meetings' sign patterns) for
   ensemble -> ensemble + prosody agent and timing -> prosody agent.

Run from dialogue_act_memory/:  python robustness_summary.py --root results/robustness --datasets mrda ami
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "ensemble"


def fmt(r, key="delta_accuracy"):
    if r is None:
        return "n/a"
    lo, hi = r[f"{key}_ci_low"], r[f"{key}_ci_high"]
    star = "*" if (lo > 0 or hi < 0) else ""
    return f"{100 * r[key]:+.2f}{star} [{100 * lo:.2f}, {100 * hi:.2f}]"


def contrast(cdf, split, name):
    m = cdf[(cdf.split == split) & (cdf.base == BASE) & (cdf.contrast == name)]
    return None if m.empty else m.iloc[0]


def sensitivity(root, ds):
    rows = []
    for d in sorted((root / ds).glob("*")):
        if not (d / "timing_agent_contrasts.csv").exists():
            continue
        cdf = pd.read_csv(d / "timing_agent_contrasts.csv")
        cfg = json.loads((d / "timing_agent_config.json").read_text())
        row = {"variant": d.name, "n_target_TEST": cfg["n_target"].get("TEST")}
        for split in ("LOMO_DEV", "TEST"):
            row[f"agent_vs_seeds_{split}"] = fmt(contrast(cdf, split, "prosody agent vs base"))
            row[f"prosody_vs_timing_{split}"] = fmt(contrast(cdf, split, "PRIMARY prosody vs timing"))
            r = contrast(cdf, split, "prosody agent vs base")
            row[f"mf1_{split}"] = fmt(r, "delta_macro_f1")
        rows.append(row)
    return pd.DataFrame(rows)


def weights(root, ds):
    out = []
    for d in sorted((root / ds).glob("*")):
        f = d / "timing_agent_weights.csv"
        if not f.exists():
            continue
        w = pd.read_csv(f)
        w = w[(w.base == BASE) & (w.agent == "prosody_agent")]
        lomo = w[w.held_out_meeting != "ALL_DEV->TEST"].w
        test = w[w.held_out_meeting == "ALL_DEV->TEST"].w
        vc = lomo.value_counts().sort_index()
        out.append({"variant": d.name, "meetings": len(lomo), "w_DEV->TEST": float(test.iloc[0]) if len(test) else np.nan,
                    "LOMO_min": lomo.min(), "LOMO_median": lomo.median(), "LOMO_max": lomo.max(),
                    "share_equal_to_TEST_w": float(np.mean(lomo == test.iloc[0])) if len(test) else np.nan,
                    "LOMO_counts": "; ".join(f"{k:g}:{v}" for k, v in vc.items())})
    return pd.DataFrame(out)


def coverage(root, ds):
    f = root / ds / "base" / "examples.csv"
    if not f.exists():
        return None
    e = pd.read_csv(f)
    return {s: float(e[e.split == s].loudness_spkz.isna().mean()) for s in ("LOMO_DEV", "TEST")}


def signflip(y, a, b, meetings, max_exact=20, n_random=200_000, seed=1729):
    """Two-sided sign-flip test of the pooled accuracy difference, meetings as units."""
    uniq = sorted(set(meetings.tolist()))
    d = np.array([np.sum(b[meetings == m] == y[meetings == m]) - np.sum(a[meetings == m] == y[meetings == m])
                  for m in uniq], dtype=float)
    obs = d.sum()
    if len(uniq) <= max_exact:
        bits = (np.arange(2 ** len(uniq), dtype=np.int64)[:, None] >> np.arange(len(uniq))) & 1
        signs = (1 - 2 * bits).astype(np.float32)
    else:
        signs = np.random.default_rng(seed).choice([1, -1], size=(n_random, len(uniq)))
    null = signs @ d
    p = float(np.mean(np.abs(null) >= abs(obs) - 1e-9))
    return 100 * obs / len(y), p, int(np.sum(d > 0)), len(uniq)


def permutation(root, ds):
    f = root / ds / "base" / "system_predictions.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    rows = []
    for split in ("LOMO_DEV", "TEST"):
        y, m = z[f"{split}__y"], z[f"{split}__meetings"]
        for name, a, b in [("prosody agent vs seeds", BASE, f"{BASE}+prosody_agent"),
                           ("PRIMARY prosody vs timing", f"{BASE}+timing_agent", f"{BASE}+prosody_agent"),
                           ("loudness:spkz vs loudness:raw", f"{BASE}+loudness_raw_agent", f"{BASE}+loudness_spkz_agent")]:
            if f"{split}__{a}" not in z.files or f"{split}__{b}" not in z.files:
                continue
            dacc, p, pos, n = signflip(y, z[f"{split}__{a}"], z[f"{split}__{b}"], m)
            rows.append({"split": split, "contrast": name, "delta_acc": round(dacc, 2), "p_signflip": round(p, 4),
                         "meetings_positive": f"{pos}/{n}"})
    return pd.DataFrame(rows)


def norm_ablation(root, ds):
    d = root / ds / "base"
    if not (d / "timing_agent_contrasts.csv").exists():
        return None
    cdf = pd.read_csv(d / "timing_agent_contrasts.csv")
    rows = []
    for split in ("LOMO_DEV", "TEST"):
        for spec in ("loudness", "loudness:raw", "loudness:spkz", "spkz"):
            r = contrast(cdf, split, f"ABL {spec} vs timing")
            rows.append({"split": split, "agent": spec, "vs_timing_acc": fmt(r), "vs_timing_mf1": fmt(r, "delta_macro_f1")})
    out = pd.DataFrame(rows)
    # direct paired bootstrap spkz vs raw
    try:
        import experiment_mrda_oracle_gap_diagnostics as g
        z = np.load(d / "system_predictions.npz", allow_pickle=True)
        L = len(z["labels"])
        extra = []
        for split in ("LOMO_DEV", "TEST"):
            a, b = f"{split}__{BASE}+loudness_raw_agent", f"{split}__{BASE}+loudness_spkz_agent"
            if a in z.files and b in z.files:
                bs = g.paired_meeting_bootstrap(z[f"{split}__y"], z[a], z[b], z[f"{split}__meetings"], L, 1000, 1729)
                extra.append({"split": split, "agent": "spkz minus raw (direct)", "vs_timing_acc": fmt(bs),
                              "vs_timing_mf1": fmt(bs, "delta_macro_f1")})
        out = pd.concat([out, pd.DataFrame(extra)], ignore_index=True)
    except Exception as exc:  # helper module missing: contrasts above still printed
        print(f"(direct spkz-vs-raw bootstrap skipped: {exc})")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("results/robustness"))
    ap.add_argument("--datasets", nargs="+", default=["mrda", "ami"])
    a = ap.parse_args()
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
    for ds in a.datasets:
        print(f"\n################ {ds.upper()} ################")
        s = sensitivity(a.root, ds)
        print("\n== 1. Target-threshold sensitivity (delta accuracy pp [95% CI]; mf1 = prosody agent vs seeds) ==")
        print(s.to_string(index=False) if not s.empty else "no runs found")
        w = weights(a.root, ds)
        print("\n== 2. Fusion-weight stability (prosody agent on seed ensemble) ==")
        print(w.to_string(index=False) if not w.empty else "no runs found")
        c = coverage(a.root, ds)
        print("\n== 3. Target utterances without a speaker z-score (no earlier speech of that speaker) ==")
        print(c if c is not None else "examples.csv not found")
        n = norm_ablation(a.root, ds)
        print("\n== 4. Raw vs speaker-normalised loudness (agents = text + timing + subset) ==")
        print(n.to_string(index=False) if n is not None else "base run not found")
        p = permutation(a.root, ds)
        print("\n== 5. Meeting-level sign-flip permutation test (delta accuracy pp, two-sided p) ==")
        print(p.to_string(index=False) if p is not None else "base run not found")


if __name__ == "__main__":
    main()
