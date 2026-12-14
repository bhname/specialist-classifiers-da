#!/usr/bin/env python3
"""Paper tables (CPU): baseline seed spreads and per-class F1, from files the study already wrote.

Self-contained (numpy + pandas): no data loader needed. Gold labels, utterance ids and meetings come
from a system_predictions.npz written by experiment_timing_agent.py (e.g. results/mrda_final_agents_acc_v2).

seed-spread
-----------
  --config NAME=run1.npz,run2.npz,...   one configuration, one predictions.npz per seed (repeatable);
                                        the seed is read from a 'seed_<n>' folder in the path
  --single NAME=path.npz                a single run reported as is (e.g. the original Stage 1 cache)
  --reference "NAME=ACC/MF1"            published numbers to compare with (use nan when not reported)
  --selection-seed 42                   the seed the history size was chosen with
Reports per seed and per configuration: accuracy, macro-F1, weighted F1 on DEV and TEST; mean, sd
(ddof 1), min, max; the mean WITHOUT the selection seed (unbiased by the history ablation); and, per
reference, the gap to the mean in sd units.

per-class
---------
  --system-npz system_predictions.npz   --system LABEL=name_in_npz (repeatable, table column order)
  --pair TREAT:CONTROL                   per-class F1 difference with a paired whole-meeting bootstrap CI
  --train-support-csv final_per_class.csv (optional; experiment_final_gap_attribution.py output:
                                          columns label, train_support) -> frequency buckets
Writes a long CSV, a Markdown table and a LaTeX table, plus macro-F1 per frequency bucket
(frequent >= 1000 TRAIN examples, mid 200-999, rare < 200; TEST support when TRAIN counts are absent).

Examples
--------
  python experiment_paper_tables.py seed-spread --gold-npz results/mrda_final_agents_acc_v2/system_predictions.npz \
     --config large_h45=C/large_h45/seed_42/predictions.npz,C/large_h45/seed_44/predictions.npz,C/large_h45/seed_46/predictions.npz \
     --single stage1=<stage1 cache npz> --reference "Speaker Graph=66.32/40.06" --output-dir results/mrda_paper_tables
  python experiment_paper_tables.py per-class --system-npz results/mrda_final_agents_acc_v2/system_predictions.npz \
     --system "Stage 1=stage1" --system "+ 3 seeds=ensemble" --system "Final=ensemble+prosody_agent" \
     --pair Final:"Stage 1" --train-support-csv results/mrda_final_gap_attribution/final_per_class.csv \
     --output-dir results/mrda_paper_tables
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SPLITS = {"DEV": "LOMO_DEV", "TEST": "TEST"}  # split name in prediction files -> key prefix in system npz


# =============================================================================
# metrics
# =============================================================================

def confusion(y, p, L):
    return np.bincount(np.asarray(y, np.int64) * L + np.asarray(p, np.int64), minlength=L * L).reshape(L, L).astype(float)


def per_class_f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    denom = cm.sum(-1) + cm.sum(-2)
    return np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)


def metrics(y, p, L):
    cm = confusion(y, p, L)
    f1, sup = per_class_f1(cm), cm.sum(1)
    return {"accuracy": float(np.trace(cm) / max(1, cm.sum())), "macro_f1": float(f1.mean()),
            "weighted_f1": float((f1 * sup).sum() / max(1, sup.sum()))}


# =============================================================================
# loading
# =============================================================================

def load_gold(path: Path):
    z = np.load(path, allow_pickle=False)
    labels = [str(x) for x in z["labels"]]
    gold = {}
    for split, key in SPLITS.items():
        gold[split] = {"ids": [str(x) for x in z[f"{key}__ids"]], "y": z[f"{key}__y"].astype(np.int64),
                       "meetings": np.asarray([str(x) for x in z[f"{key}__meetings"]])}
    return z, labels, gold


def _find(data, split, kind):
    for k in (f"{split.lower()}_{kind}", f"{split}_{kind}", f"{split.lower()}/{kind}"):
        if k in data.files:
            return k
    return None


def load_preds(path: str, gold, labels) -> Dict[str, np.ndarray]:
    """argmax predictions of a predictions.npz / Stage-1 cache, aligned to the gold ids."""
    out = {}
    with np.load(path, allow_pickle=False) as d:
        if "labels" in d.files and [str(x) for x in d["labels"]] != labels:
            raise SystemExit(f"{path}: label order differs from the gold file.")
        for split in SPLITS:
            ki, kl = _find(d, split, "ids"), _find(d, split, "logits")
            if ki is None or kl is None:
                raise SystemExit(f"{path} lacks {split.lower()}_ids / {split.lower()}_logits (keys: {d.files}).")
            ids, logits = [str(x) for x in d[ki]], np.asarray(d[kl])
            if logits.shape[1] != len(labels):
                raise SystemExit(f"{path}: {logits.shape[1]} logit columns, {len(labels)} labels.")
            pos = {u: i for i, u in enumerate(ids)}
            miss = [u for u in gold[split]["ids"] if u not in pos]
            if miss:
                raise SystemExit(f"{path}: {len(miss)} {split} ids missing (e.g. {miss[:3]}).")
            out[split] = logits[[pos[u] for u in gold[split]["ids"]]].argmax(1)
    return out


def seed_of(path: str):
    m = re.search(r"seed[_-]?(\d+)", path)
    return int(m.group(1)) if m else None


# =============================================================================
# seed-spread
# =============================================================================

def seed_spread(args):
    _, labels, gold = load_gold(args.gold_npz)
    L = len(labels)
    runs: List[dict] = []
    for spec in args.config:
        name, files = spec.split("=", 1)
        for f in [x for x in files.split(",") if x]:
            p = load_preds(f, gold, labels)
            for split in SPLITS:
                runs.append({"config": name, "seed": seed_of(f), "split": split, "file": f,
                             **metrics(gold[split]["y"], p[split], L)})
    for spec in args.single:
        name, f = spec.split("=", 1)
        p = load_preds(f, gold, labels)
        for split in SPLITS:
            runs.append({"config": name, "seed": seed_of(f), "split": split, "file": f, "single": True,
                         **metrics(gold[split]["y"], p[split], L)})
    rdf = pd.DataFrame(runs)
    rows = []
    for (name, split), d in rdf.groupby(["config", "split"], sort=False):
        for m in ("accuracy", "macro_f1", "weighted_f1"):
            v = d[m].to_numpy() * 100
            fresh = d[d.seed != args.selection_seed][m].to_numpy() * 100
            rows.append({"config": name, "split": split, "metric": m, "n_seeds": len(v),
                         "seeds": ",".join(str(s) for s in d.seed.tolist()),
                         "mean": v.mean(), "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
                         "min": v.min(), "max": v.max(),
                         f"mean_without_seed{args.selection_seed}": fresh.mean() if len(fresh) else np.nan,
                         f"seed{args.selection_seed}": float(d[d.seed == args.selection_seed][m].iloc[0] * 100)
                         if (d.seed == args.selection_seed).any() else np.nan})
    sdf = pd.DataFrame(rows)
    refs = []
    for spec in args.reference:
        rname, vals = spec.split("=", 1)
        acc, mf1 = (float(x) for x in vals.split("/"))
        for _, r in sdf[(sdf.split == "TEST") & sdf.metric.isin(["accuracy", "macro_f1"])].iterrows():
            ref = acc if r.metric == "accuracy" else mf1
            if np.isnan(ref):
                continue
            refs.append({"config": r.config, "reference": rname, "metric": r.metric, "reference_value": ref,
                         "mean": r["mean"], "gap": r["mean"] - ref,
                         "gap_in_sd": (r["mean"] - ref) / r.sd if r.sd and not np.isnan(r.sd) else np.nan,
                         "all_seeds_above": bool((rdf[(rdf.config == r.config) & (rdf.split == "TEST")][r.metric] * 100 > ref).all())})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rdf.to_csv(args.output_dir / "seed_spread_runs.csv", index=False)
    sdf.to_csv(args.output_dir / "seed_spread_summary.csv", index=False)
    pd.DataFrame(refs).to_csv(args.output_dir / "seed_spread_vs_references.csv", index=False)

    pd.set_option("display.width", 220)
    print("=== Per run (%) ===")
    show = rdf[["config", "seed", "split", "accuracy", "macro_f1"]].copy()
    show[["accuracy", "macro_f1"]] = (show[["accuracy", "macro_f1"]] * 100).round(2)
    print(show.to_string(index=False))
    print("\n=== Summary (%, sd with ddof 1) ===")
    for _, r in sdf[sdf.metric != "weighted_f1"].iterrows():
        fresh = r[f"mean_without_seed{args.selection_seed}"]
        print(f"  {r.config:14s} {r.split:4s} {r.metric:9s} {r['mean']:.2f} ± {r.sd:.2f}  "
              f"[{r['min']:.2f}, {r['max']:.2f}]  n={r.n_seeds}  without seed {args.selection_seed}: {fresh:.2f}")
    if refs:
        print("\n=== Against published numbers (TEST) ===")
        for r in refs:
            print(f"  {r['config']:14s} vs {r['reference']:16s} {r['metric']:9s} {r['mean']:.2f} - "
                  f"{r['reference_value']:.2f} = {r['gap']:+.2f}  ({r['gap_in_sd']:+.1f} sd; every seed above: {r['all_seeds_above']})")
    print(f"\nSaved to {args.output_dir}")


# =============================================================================
# per-class
# =============================================================================

def per_class(args):
    z, labels, gold = load_gold(args.system_npz)
    L = len(labels)
    systems = [s.split("=", 1) for s in args.system]
    train_sup = {}
    if args.train_support_csv:
        t = pd.read_csv(args.train_support_csv)
        train_sup = dict(zip(t["label"].astype(str), t["train_support"].astype(int)))
    rng = np.random.default_rng(args.bootstrap_seed)
    long_rows, bucket_rows = [], []
    for split, key in SPLITS.items():
        y, meet = gold[split]["y"], gold[split]["meetings"]
        preds = {}
        for disp, name in systems:
            k = f"{key}__{name}"
            if k not in z.files:
                avail = sorted(x.split("__", 1)[1] for x in z.files if x.startswith(key + "__"))
                raise SystemExit(f"system '{name}' not in {args.system_npz} (available: {avail})")
            preds[disp] = z[k].astype(np.int64)
        f1 = {d: per_class_f1(confusion(y, p, L)) for d, p in preds.items()}
        sup = np.bincount(y, minlength=L)
        # paired whole-meeting bootstrap of per-class F1 differences
        uniq = sorted(set(meet.tolist()))
        mi = np.asarray([uniq.index(m) for m in meet])
        M = len(uniq)
        cms = {d: np.zeros((M, L, L)) for d in preds}
        for d, p in preds.items():
            np.add.at(cms[d], (mi, y, p), 1.0)
        draws = rng.integers(0, M, size=(args.bootstrap_samples, M))
        W = np.zeros((args.bootstrap_samples, M))
        np.add.at(W, (np.repeat(np.arange(args.bootstrap_samples), M), draws.ravel()), 1.0)
        boot = {d: per_class_f1(np.einsum("bm,mij->bij", W, cms[d])) for d in preds}
        for i, lab in enumerate(labels):
            if sup[i] == 0 and train_sup.get(lab, 0) == 0:
                continue
            row = {"split": split, "label": lab, "train_support": train_sup.get(lab, np.nan), "support": int(sup[i])}
            for d in preds:
                row[f"F1 {d}"] = 100 * f1[d][i]
            for pr in args.pair:
                a, b = pr.split(":", 1)
                diff = 100 * (boot[a][:, i] - boot[b][:, i])
                row[f"d {a} - {b}"] = 100 * (f1[a][i] - f1[b][i])
                row[f"d {a} - {b} lo"], row[f"d {a} - {b} hi"] = np.percentile(diff, [2.5, 97.5])
            long_rows.append(row)
        # frequency buckets
        ref = np.asarray([train_sup.get(l, np.nan) for l in labels], float) if train_sup else sup.astype(float)
        cuts = (1000, 200) if train_sup else (100, 20)
        for bname, m in ((f"frequent (>= {cuts[0]})", ref >= cuts[0]), (f"mid ({cuts[1]}-{cuts[0] - 1})", (ref >= cuts[1]) & (ref < cuts[0])),
                         (f"rare (< {cuts[1]})", ref < cuts[1])):
            m = m & ((sup > 0) | (ref > 0))
            if not m.any():
                continue
            br = {"split": split, "bucket": bname, "basis": "TRAIN count" if train_sup else "TEST support",
                  "n_classes": int(m.sum()), "examples": int(sup[m].sum())}
            for d in preds:
                br[f"macro-F1 {d}"] = 100 * f1[d][m].mean()
            bucket_rows.append(br)
    df = pd.DataFrame(long_rows)
    bdf = pd.DataFrame(bucket_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_dir / "per_class_f1.csv", index=False)
    bdf.to_csv(args.output_dir / "per_class_buckets.csv", index=False)

    # Markdown + LaTeX for TEST, sorted by TRAIN (or TEST) support
    t = df[df.split == "TEST"].copy()
    t = t.sort_values("train_support" if train_sup else "support", ascending=False)
    disp = [d for d, _ in systems]
    def fmt_pair(r, pr):
        a, b = pr.split(":", 1)
        lo, hi = r[f"d {a} - {b} lo"], r[f"d {a} - {b} hi"]
        star = "*" if lo > 0 or hi < 0 else ""
        return f"{r[f'd {a} - {b}']:+.1f}{star} [{lo:+.1f}, {hi:+.1f}]"
    head = ["Label"] + (["TRAIN n"] if train_sup else []) + ["TEST n"] + [f"F1 {d}" for d in disp] + \
           [f"Δ {p.replace(':', ' − ')}" for p in args.pair]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    tex = ["\\begin{tabular}{l" + "r" * (len(head) - 1) + "}", "\\toprule",
           " & ".join(h.replace("Δ", "$\\Delta$").replace("−", "--") for h in head) + " \\\\", "\\midrule"]
    for _, r in t.iterrows():
        cells = [r.label] + ([f"{int(r.train_support)}" if not np.isnan(r.train_support) else "–"] if train_sup else []) + \
                [f"{r.support}"] + [f"{r[f'F1 {d}']:.1f}" for d in disp] + [fmt_pair(r, p) for p in args.pair]
        md.append("| " + " | ".join(cells) + " |")
        tex.append(" & ".join(c.replace("_", "\\_").replace("[", "{[}").replace("]", "{]}") for c in cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (args.output_dir / "per_class_test.md").write_text("\n".join(md) + "\n\n* = 95% bootstrap CI excludes 0\n")
    (args.output_dir / "per_class_test.tex").write_text("\n".join(tex) + "\n")

    pd.set_option("display.width", 240)
    print("\n".join(md))
    print("\n* = 95% CI (paired whole-meeting bootstrap) excludes 0\n")
    print("=== Macro-F1 by frequency bucket ===")
    print(bdf.round(2).to_string(index=False))
    print(f"\nSaved to {args.output_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed-spread")
    s.add_argument("--gold-npz", type=Path, required=True)
    s.add_argument("--config", action="append", default=[])
    s.add_argument("--single", action="append", default=[])
    s.add_argument("--reference", action="append", default=[])
    s.add_argument("--selection-seed", type=int, default=42)
    s.add_argument("--output-dir", type=Path, required=True)
    c = sub.add_parser("per-class")
    c.add_argument("--system-npz", type=Path, required=True)
    c.add_argument("--system", action="append", required=True)
    c.add_argument("--pair", action="append", default=[])
    c.add_argument("--train-support-csv", type=Path, default=None)
    c.add_argument("--bootstrap-samples", type=int, default=1000)
    c.add_argument("--bootstrap-seed", type=int, default=1729)
    c.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    seed_spread(args) if args.cmd == "seed-spread" else per_class(args)


if __name__ == "__main__":
    main()
