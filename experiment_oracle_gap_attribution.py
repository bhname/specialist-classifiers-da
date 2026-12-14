#!/usr/bin/env python3
"""Oracle-gap attribution: which missing information could close the reachable gap?

Purpose
-------
Before building another agent, measure where Stage-1 errors (and the part that an ensemble
oracle can repair) sit, by information source. Each Stage-1 error on DEV/TEST is tagged with
non-exclusive flags:

  ambiguous_text   the exact normalised utterance text occurs >= --min-text-count times in
                   TRAIN with a majority-label share < --ambiguity-share
                   (e.g. "yeah", "okay", "right"); words alone cannot decide it
  short            <= --short-words words
  long_range_ap    MRDA only: the utterance answers an adjacency pair whose 'a' part lies more
                   than --long-range utterances back (outside the history window)
  rare_label       gold label has < --rare-train-count TRAIN examples
  speaker_change   previous utterance (same meeting) is by another speaker

It also writes an exclusive "primary cause" (first matching flag, in --cause-order).

For every flag it reports:
  * Stage-1 errors, error rate, share of all errors
  * oracle-repairable errors (any member of --members right where Stage 1 is wrong)
  * what the uniform ensemble (Stage 1 + members) already repairs / damages there
  * per-model fixes/breaks (--model), and the difference to a reference seed model
    (--reference), i.e. complementarity BEYOND a seed

Timing probe (cheap prosody proxy, causal)
------------------------------------------
Utterance timestamps carry turn-taking information that text lacks (duration, pause before the
utterance, overlap with the previous speaker, speaking rate). The probe tests whether that
information helps at all, before anyone builds an audio agent:

  base    multinomial logistic regression on Stage-1 log-probabilities  (recalibration control)
  timing  the same + timing features
Both are cross-fitted leave-one-meeting-out on DEV (LOMO-DEV), then refit on all DEV and applied
to TEST once. The contrast timing - base isolates the information in timing (the control absorbs
any gain from mere recalibration). Only the current and earlier utterances are used.

Example
-------
  python experiment_oracle_gap_attribution.py --data-path data/meetings_ICSI \
      --output-dir results/mrda_gap_attribution \
      --stage1-npz results/mrda_consensus_macro_f1_rescore_seed42/stage1_inference_cache/inference_efbedcb9b9b3.npz \
      --members C/mtplain_h45/seed_42/predictions.npz,C/mtplain_h45/seed_44/predictions.npz,... \
      --model large44=C/large_h45/seed_44/predictions.npz --model tm42=... --reference large44
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import experiment_mrda_oracle_gap_diagnostics as g

SPLITS = ("DEV", "TEST")
FLAGS = ("ambiguous_text", "short", "long_range_ap", "rare_label", "speaker_change")
TIMING_FEATURES = ("log_duration", "pause_prev", "pause_prev_same_speaker", "overlap_prev",
                   "overlap_amount", "speaker_change", "log_words", "words_per_sec",
                   "pause_lt_0", "pause_gt_1s", "duration_lt_05s", "n_speakers_last10")
_PUNCT = re.compile(r"[^\w\s']+")


# =============================================================================
# Example accessors
# =============================================================================

def _first_attr(e: Any, names: Sequence[str], default=None):
    for a in names:
        try:
            v = getattr(e, a)
        except AttributeError:
            continue
        if v not in (None, ""):
            return v
    return default


def text_of(e: Any) -> str:
    v = _first_attr(e, ("text", "utterance", "transcript", "clean_text"))
    if v is None:
        raise AttributeError("Examples have no text attribute (tried text/utterance/transcript/clean_text).")
    return str(v)


def speaker_of(e: Any) -> str:
    return str(_first_attr(e, ("speaker_id", "speaker", "participant", "participant_id"), "UNK"))


def times_of(e: Any) -> Tuple[Optional[float], Optional[float]]:
    s = _first_attr(e, ("starttime", "start_time", "start", "begin"))
    t = _first_attr(e, ("endtime", "end_time", "end", "stop"))
    try:
        s = float(s) if s is not None else None
        t = float(t) if t is not None else None
    except (TypeError, ValueError):
        return None, None
    return s, t


def norm_text(t: str) -> str:
    return " ".join(_PUNCT.sub(" ", t.lower()).split())


# =============================================================================
# Flags
# =============================================================================

def text_table(train_rows: Sequence[Any]) -> Dict[str, Counter]:
    table: Dict[str, Counter] = defaultdict(Counter)
    for e in train_rows:
        table[norm_text(text_of(e))][e.label] += 1
    return table


def ordered_meetings(rows: Sequence[Any]) -> Dict[str, List[int]]:
    """Indices per meeting, in time order (start, end, loader position)."""
    by: Dict[str, List[int]] = defaultdict(list)
    for i, e in enumerate(rows):
        by[e.meeting_id].append(i)
    for mid, idx in by.items():
        def key(i):
            s, t = times_of(rows[i])
            return (s if s is not None else float(i), t if t is not None else 0.0, i)
        by[mid] = sorted(idx, key=key)
    return by


def speaker_change_flags(rows: Sequence[Any]) -> np.ndarray:
    out = np.zeros(len(rows), bool)
    for idx in ordered_meetings(rows).values():
        for p, i in enumerate(idx):
            out[i] = p > 0 and speaker_of(rows[idx[p - 1]]) != speaker_of(rows[i])
    return out


def ap_offsets(rows: Sequence[Any], ns: argparse.Namespace, field: str, max_offset: int) -> Optional[np.ndarray]:
    """Distance (in text-bearing utterances) to the answered 'a' part; 0 = none within range.
    -1 marks 'b' parts whose 'a' part is farther than max_offset (or missing)."""
    try:
        import experiment_capability_finetune as cap
    except Exception as exc:  # pragma: no cover
        print(f"NOTE: adjacency analysis skipped ({exc}).")
        return None
    try:
        off = cap.ds_targets(rows, ns, field, max_offset)
        has_b = cap.ds_targets(rows, ns, field, 10 ** 6)  # unbounded search: >0 when any 'a' part exists
    except Exception as exc:
        print(f"NOTE: adjacency analysis skipped ({type(exc).__name__}: {exc}).")
        return None
    out = off.copy()
    out[(off == 0) & (has_b > 0)] = -1
    return out


def timing_features(rows: Sequence[Any]) -> Tuple[np.ndarray, float]:
    X = np.zeros((len(rows), len(TIMING_FEATURES)), np.float64)
    valid = 0
    for idx in ordered_meetings(rows).values():
        last_end_by_spk: Dict[str, float] = {}
        prev_end, prev_spk = None, None
        recent: List[str] = []
        for i in idx:
            e = rows[i]
            s, t = times_of(e)
            spk = speaker_of(e)
            n_words = max(1, len(text_of(e).split()))
            ok = s is not None and t is not None and t >= s
            valid += ok
            dur = (t - s) if ok else 0.0
            pause = (s - prev_end) if (ok and prev_end is not None) else 0.0
            pause_same = (s - last_end_by_spk[spk]) if (ok and spk in last_end_by_spk) else 10.0
            change = float(prev_spk is not None and prev_spk != spk)
            X[i] = [np.log1p(dur), np.clip(pause, -5, 10), np.clip(pause_same, -5, 30),
                    float(pause < 0), np.clip(-pause, 0, 5), change, np.log(n_words),
                    np.clip(n_words / max(dur, 0.1), 0, 15), float(pause < 0), float(pause > 1.0),
                    float(dur < 0.5), float(len(set(recent[-10:])))]
            if ok:
                prev_end = t if prev_end is None else max(prev_end, t)
                last_end_by_spk[spk] = t
            prev_spk = spk
            recent.append(spk)
    return X, valid / max(1, len(rows))


# =============================================================================
# Analysis
# =============================================================================

def load_logits(path: str, ids: Dict[str, List[str]], what: str) -> Dict[str, np.ndarray]:
    loaded = g.load_split_npz(Path(path))
    return {s: g.align(loaded[s][0], loaded[s][1], ids[s], what) for s in SPLITS}


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def category_rows(split, cats: Dict[str, np.ndarray], y, s1, members_pred, ens_pred, n_err_total, n_rep_total):
    s1_wrong = s1 != y
    rep = s1_wrong & (members_pred == y[:, None]).any(1) if members_pred is not None else np.zeros_like(s1_wrong)
    rows = []
    for name, mask in cats.items():
        n = int(mask.sum())
        e = int((s1_wrong & mask).sum())
        r = int((rep & mask).sum())
        row = {"split": split, "category": name, "n": n, "share_of_examples": n / len(y),
               "stage1_errors": e, "stage1_error_rate": e / max(1, n),
               "share_of_stage1_errors": e / max(1, n_err_total),
               "oracle_repairable": r, "share_of_repairable": r / max(1, n_rep_total),
               "repairable_rate_of_errors": r / max(1, e)}
        if ens_pred is not None:
            fx = int((mask & s1_wrong & (ens_pred == y)).sum())
            br = int((mask & ~s1_wrong & (ens_pred != y)).sum())
            row.update({"ensemble_repairs": fx, "ensemble_damage": br, "ensemble_net": fx - br,
                        "ensemble_share_of_repairable_captured": (fx - br) / max(1, r)})
        rows.append(row)
    return rows


def lr_probe(X_dev, y_dev, m_dev, X_test, n_labels, C, max_iter) -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def fit_predict(Xa, ya, Xb):
        sc = StandardScaler().fit(Xa)
        clf = LogisticRegression(C=C, max_iter=max_iter)
        clf.fit(sc.transform(Xa), ya)
        p = np.full((len(Xb), n_labels), -1e9)
        p[:, clf.classes_] = clf.predict_log_proba(sc.transform(Xb))
        return p.argmax(1)

    oof = np.zeros(len(y_dev), np.int64)
    for m in np.unique(m_dev):
        te = m_dev == m
        oof[te] = fit_predict(X_dev[~te], y_dev[~te], X_dev[te])
    return oof, fit_predict(X_dev, y_dev, X_test)


def main() -> None:
    args = build_parser().parse_args()
    args.base_argv = shlex.split(args.base_args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits, labels, ns = g.load_examples(args.data_path, args.history_size, args.no_progress, args.base_argv)
    L = len(labels)
    l2i = {x: i for i, x in enumerate(labels)}
    ids = {s: [e.unique_id for e in splits[s]] for s in SPLITS}
    ys = {s: np.asarray([l2i[e.label] for e in splits[s]]) for s in SPLITS}
    meet = {s: np.asarray([e.meeting_id for e in splits[s]]) for s in SPLITS}

    stage1_path = g.resolve_npz(args.stage1_npz)
    if stage1_path is None:
        raise ValueError("--stage1-npz is required.")
    s1_logits = load_logits(str(stage1_path), ids, "Stage1")
    s1 = {s: s1_logits[s].argmax(1) for s in SPLITS}

    member_paths = [p for p in args.members.split(",") if p] if args.members else []
    member_logits = [load_logits(p, ids, p) for p in member_paths]
    models = dict(spec.split("=", 1) for spec in args.model)
    model_pred = {k: {s: v.argmax(1) for s, v in load_logits(p, ids, k).items()} for k, p in models.items()}
    if args.reference and args.reference not in model_pred:
        raise ValueError(f"--reference {args.reference!r} must be one of the --model names.")

    # ---- flags --------------------------------------------------------------------------
    ttab = text_table(splits["TRAIN"])
    train_freq = Counter(e.label for e in splits["TRAIN"])
    readiness: Dict[str, Any] = {"labels": L, "members": member_paths, "models": models}
    flags: Dict[str, Dict[str, np.ndarray]] = {}
    extra: Dict[str, Dict[str, np.ndarray]] = {}
    for s in SPLITS:
        rows = splits[s]
        nt = [norm_text(text_of(e)) for e in rows]
        cnt = np.asarray([sum(ttab[t].values()) for t in nt])
        maj_share = np.asarray([(max(ttab[t].values()) / sum(ttab[t].values())) if ttab[t] else 1.0 for t in nt])
        maj_label = [ttab[t].most_common(1)[0][0] if ttab[t] else None for t in nt]
        n_words = np.asarray([len(text_of(e).split()) for e in rows])
        f = {
            "ambiguous_text": (cnt >= args.min_text_count) & (maj_share < args.ambiguity_share),
            "short": n_words <= args.short_words,
            "rare_label": np.asarray([train_freq[e.label] < args.rare_train_count for e in rows]),
            "speaker_change": speaker_change_flags(rows),
        }
        offs = ap_offsets(rows, ns, args.adjacency_field, args.long_range) if not args.no_adjacency else None
        if offs is not None:
            f["long_range_ap"] = offs == -1
            extra.setdefault(s, {})["ap_offset"] = offs
        flags[s] = f
        extra.setdefault(s, {}).update({"text_count": cnt, "text_major_share": maj_share, "n_words": n_words,
                                        "text_major_is_gold": np.asarray([m == e.label for m, e in zip(maj_label, rows)])})
        tf, cov = timing_features(rows)
        extra[s]["timing"] = tf
        readiness[f"{s}_timing_coverage"] = cov
        readiness[f"{s}_adjacency_available"] = offs is not None
    readiness["example_fields"] = sorted(k for k in vars(getattr(splits["DEV"][0], "raw", splits["DEV"][0])).keys()) \
        if hasattr(getattr(splits["DEV"][0], "raw", splits["DEV"][0]), "__dict__") else []

    order = [c for c in args.cause_order.split(",") if c]
    cat_rows, cause_rows, model_rows, class_rows = [], [], [], []
    for s in SPLITS:
        y, p1 = ys[s], s1[s]
        f = flags[s]
        mp = np.stack([m[s].argmax(1) for m in member_logits], 1) if member_logits else None
        ens = None
        if member_logits:
            ens = np.mean([log_softmax(s1_logits[s])] + [log_softmax(m[s]) for m in member_logits], 0).argmax(1)
        wrong = p1 != y
        rep_all = wrong & (mp == y[:, None]).any(1) if mp is not None else np.zeros_like(wrong)
        cats = {"all": np.ones(len(y), bool), **f}
        cats["none_of_the_above"] = ~np.any(np.stack(list(f.values()), 1), 1)
        cat_rows += category_rows(s, cats, y, p1, mp, ens, int(wrong.sum()), int(rep_all.sum()))

        # exclusive primary cause
        cause = np.full(len(y), "other", dtype=object)
        for c in reversed([c for c in order if c in f]):
            cause[f[c]] = c
        excl = {f"cause={c}": cause == c for c in [c for c in order if c in f] + ["other"]}
        cause_rows += category_rows(s, excl, y, p1, mp, ens, int(wrong.sum()), int(rep_all.sum()))

        # per-model complementarity, per category
        for name, pr in model_pred.items():
            for cname, mask in cats.items():
                fx = int((mask & wrong & (pr[s] == y)).sum())
                br = int((mask & ~wrong & (pr[s] != y)).sum())
                model_rows.append({"split": s, "model": name, "category": cname, "fixes": fx, "breaks": br,
                                   "net": fx - br, "oracle_with_stage1": fx})
        # per-class
        for i, lab in enumerate(labels):
            m = y == i
            if not m.any():
                continue
            class_rows.append({"split": s, "label": lab, "train_support": train_freq[lab], "n": int(m.sum()),
                               "stage1_errors": int((m & wrong).sum()), "stage1_recall": float(np.mean(p1[m] == i)),
                               "oracle_repairable": int((m & rep_all).sum()),
                               "ensemble_net": int((m & wrong & (ens == y)).sum() - (m & ~wrong & (ens != y)).sum()) if ens is not None else np.nan,
                               **{f"share_{k}": float(np.mean(v[m])) for k, v in f.items()}})

    cat_df, cause_df = pd.DataFrame(cat_rows), pd.DataFrame(cause_rows)
    cat_df.to_csv(args.output_dir / "attribution_by_flag.csv", index=False)
    cause_df.to_csv(args.output_dir / "attribution_primary_cause.csv", index=False)
    pd.DataFrame(class_rows).to_csv(args.output_dir / "attribution_per_class.csv", index=False)
    mdf = pd.DataFrame(model_rows)
    if len(mdf) and args.reference:
        ref = mdf[mdf.model == args.reference].set_index(["split", "category"])[["fixes", "breaks", "net"]]
        mdf = mdf.join(ref, on=["split", "category"], rsuffix="_reference")
        for k in ("fixes", "breaks", "net"):
            mdf[f"{k}_beyond_reference"] = mdf[k] - mdf[f"{k}_reference"]
    mdf.to_csv(args.output_dir / "model_complementarity.csv", index=False)

    # ---- ambiguous text table (TEST) ------------------------------------------------------
    amb = []
    t_rows = splits["TEST"]
    test_err = s1["TEST"] != ys["TEST"]
    by_text: Dict[str, List[int]] = defaultdict(list)
    for i, e in enumerate(t_rows):
        by_text[norm_text(text_of(e))].append(i)
    for t, idx in by_text.items():
        c = ttab.get(t)
        if not c or sum(c.values()) < args.min_text_count:
            continue
        tot = sum(c.values())
        amb.append({"text": t, "train_count": tot, "train_labels": len(c),
                    "train_majority": c.most_common(1)[0][0], "majority_share": c.most_common(1)[0][1] / tot,
                    "train_top3": "; ".join(f"{k}:{v}" for k, v in c.most_common(3)),
                    "test_count": len(idx), "test_stage1_errors": int(test_err[idx].sum())})
    amb_df = pd.DataFrame(amb, columns=["text", "train_count", "train_labels", "train_majority", "majority_share",
                                        "train_top3", "test_count", "test_stage1_errors"])
    amb_df.sort_values("test_stage1_errors", ascending=False).head(args.table_rows) \
        .to_csv(args.output_dir / "ambiguous_texts_test.csv", index=False)

    # text-only rule vs Stage 1 on frequent texts (how much context/model already adds)
    rule_rows = []
    for s in SPLITS:
        ex = extra[s]
        m = ex["text_count"] >= args.min_text_count
        rule_rows.append({"split": s, "frequent_text_examples": int(m.sum()),
                          "text_majority_rule_accuracy": float(np.mean(ex["text_major_is_gold"][m])) if m.any() else np.nan,
                          "stage1_accuracy_on_them": float(np.mean(s1[s][m] == ys[s][m])) if m.any() else np.nan,
                          "ambiguous_examples": int(flags[s]["ambiguous_text"].sum()),
                          "stage1_accuracy_on_ambiguous": float(np.mean(s1[s][flags[s]["ambiguous_text"]] == ys[s][flags[s]["ambiguous_text"]]))
                          if flags[s]["ambiguous_text"].any() else np.nan})
    pd.DataFrame(rule_rows).to_csv(args.output_dir / "text_rule_vs_stage1.csv", index=False)

    if "ap_offset" in extra.get("TEST", {}):
        ap = []
        for s in SPLITS:
            o, wrong = extra[s]["ap_offset"], s1[s] != ys[s]
            for name, m in (("no_b_part", o == 0), ("1", o == 1), ("2-5", (o >= 2) & (o <= 5)),
                            ("6-20", (o >= 6) & (o <= 20)), (f"21-{args.long_range}", o >= 21),
                            (f">{args.long_range}", o == -1)):
                ap.append({"split": s, "ap_distance": name, "n": int(m.sum()),
                           "stage1_error_rate": float(np.mean(wrong[m])) if m.any() else np.nan})
        pd.DataFrame(ap).to_csv(args.output_dir / "adjacency_distance.csv", index=False)

    # ---- timing probe ------------------------------------------------------------------------
    probe_rows = []
    if not args.no_timing_probe and readiness["DEV_timing_coverage"] > 0.5:
        XD, XT = log_softmax(s1_logits["DEV"]), log_softmax(s1_logits["TEST"])
        TD, TT = extra["DEV"]["timing"], extra["TEST"]["timing"]
        base_oof, base_test = lr_probe(XD, ys["DEV"], meet["DEV"], XT, L, args.probe_c, args.probe_max_iter)
        tim_oof, tim_test = lr_probe(np.hstack([XD, TD]), ys["DEV"], meet["DEV"], np.hstack([XT, TT]), L,
                                     args.probe_c, args.probe_max_iter)
        preds = {"LOMO_DEV": {"stage1": s1["DEV"], "base": base_oof, "timing": tim_oof},
                 "TEST": {"stage1": s1["TEST"], "base": base_test, "timing": tim_test}}
        for split, sp in preds.items():
            s = "DEV" if split == "LOMO_DEV" else "TEST"
            for name, p in sp.items():
                probe_rows.append({"split": split, "system": name, "contrast": "", **g.metrics(ys[s], p, L)})
            for a, b in (("stage1", "base"), ("base", "timing"), ("stage1", "timing")):
                bs = g.paired_meeting_bootstrap(ys[s], sp[a], sp[b], meet[s], L, args.bootstrap_samples, args.bootstrap_seed)
                probe_rows.append({"split": split, "system": b, "contrast": f"{b} - {a}", **bs})
        pd.DataFrame(probe_rows).to_csv(args.output_dir / "timing_probe.csv", index=False)
    elif not args.no_timing_probe:
        print("NOTE: timing probe skipped (utterance timestamps missing on most DEV examples).")
    (args.output_dir / "data_readiness.json").write_text(json.dumps(readiness, indent=2, default=str))

    # ---- report ---------------------------------------------------------------------------------
    pd.set_option("display.width", 220)
    show = cat_df[["split", "category", "n", "stage1_error_rate", "share_of_stage1_errors",
                   "oracle_repairable", "share_of_repairable"] + (["ensemble_net"] if "ensemble_net" in cat_df else [])]
    print("\n=== Stage-1 errors by flag (non-exclusive) ===")
    print(show.round(3).to_string(index=False))
    print("\n=== Primary cause (exclusive, order: " + ",".join(order) + ") ===")
    print(cause_df[show.columns].round(3).to_string(index=False))
    print("\n=== Text-majority rule vs Stage 1 ===")
    print(pd.DataFrame(rule_rows).round(4).to_string(index=False))
    if len(mdf) and args.reference:
        t = mdf[(mdf.category.isin(["all", "ambiguous_text", "short", "long_range_ap", "rare_label"]))]
        print(f"\n=== Complementarity beyond reference seed model '{args.reference}' (net = fixes - breaks vs Stage 1) ===")
        print(t.pivot_table(index=["model"], columns=["split", "category"], values="net_beyond_reference").to_string())
    if probe_rows:
        pr = pd.DataFrame(probe_rows)
        sysrows = pr[pr.contrast == ""][["split", "system", "accuracy", "macro_f1"]].copy()
        sysrows[["accuracy", "macro_f1"]] = (sysrows[["accuracy", "macro_f1"]] * 100).round(2)
        print("\n=== Timing probe (Stage-1 log-probs [+ timing], multinomial LR, LOMO-DEV / TEST) ===")
        print(sysrows.to_string(index=False))
        con = pr[pr.contrast != ""]
        for _, r in con.iterrows():
            print(f"  {r.split:8s} {r.contrast:18s} dAcc {100*r.delta_accuracy:+.2f} "
                  f"[{100*r.get('delta_accuracy_ci_low', np.nan):.2f}, {100*r.get('delta_accuracy_ci_high', np.nan):.2f}]  "
                  f"dMF1 {100*r.delta_macro_f1:+.2f} [{100*r.get('delta_macro_f1_ci_low', np.nan):.2f}, "
                  f"{100*r.get('delta_macro_f1_ci_high', np.nan):.2f}]")
    print(f"\nTiming coverage DEV/TEST: {readiness['DEV_timing_coverage']:.2%} / {readiness['TEST_timing_coverage']:.2%}; "
          f"adjacency: {readiness['DEV_adjacency_available']}")
    print(f"Saved to {args.output_dir}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-path", type=Path, default=Path("data/meetings_ICSI"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--history-size", type=int, default=45)
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--base-module", default=g.BASE_MODULE, help="AMI: experiment_ami_roberta_cascades")
    p.add_argument("--base-args", default="")
    p.add_argument("--stage1-npz", type=Path, required=True)
    p.add_argument("--members", default="", help="Comma-separated predictions.npz files: oracle / ensemble members.")
    p.add_argument("--model", action="append", default=[], help="NAME=predictions.npz for complementarity (repeatable).")
    p.add_argument("--reference", default=None, help="--model name used as the seed reference (e.g. a plain seed).")
    p.add_argument("--min-text-count", type=int, default=5)
    p.add_argument("--ambiguity-share", type=float, default=0.8)
    p.add_argument("--short-words", type=int, default=3)
    p.add_argument("--rare-train-count", type=int, default=200)
    p.add_argument("--long-range", type=int, default=45, help="AP partner farther than this many utterances = long range.")
    p.add_argument("--adjacency-field", default="adjacency")
    p.add_argument("--no-adjacency", action="store_true")
    p.add_argument("--cause-order", default="long_range_ap,ambiguous_text,rare_label,short,speaker_change")
    p.add_argument("--table-rows", type=int, default=60)
    p.add_argument("--no-timing-probe", action="store_true")
    p.add_argument("--probe-c", type=float, default=1.0)
    p.add_argument("--probe-max-iter", type=int, default=300)
    p.add_argument("--bootstrap-samples", type=int, default=1000)
    p.add_argument("--bootstrap-seed", type=int, default=1729)
    return p


if __name__ == "__main__":
    main()
