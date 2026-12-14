#!/usr/bin/env python3
"""Oracle-gap attribution for the FINAL system (Stage 1 + seeds + late prosody agent), plus a
context probe that decides whether another agent is worth building.

Inputs
------
  --system-npz     system_predictions.npz written by experiment_timing_agent.py (final run, e.g.
                   results/mrda_final_agents_acc_v2); --final-system picks the system inside it
                   (default "ensemble+prosody_agent"). LOMO_DEV predictions are used for DEV.
  --stage1-npz / --members   same Stage 1 and seed members as the final run (oracle = Stage 1 ∪ members)
  --prosody-npz    eGeMAPS features (extract_prosody_features.py) for the previous-speaker probe

Part 1: gap closure (CPU, seconds)
  For every flag (all, target = short|ambiguous, ambiguous_text, short, long_range_ap, rare_label,
  speaker_change, none): Stage-1 errors, oracle-repairable errors, what the seed ensemble and the
  final system repair / damage, the share of the repairable gap the final system captures, fixes
  beyond the oracle (labels no member predicted), and what is still repairable.
  Plus: exclusive primary cause of the remaining errors, the most frequent remaining confusions
  (gold -> predicted) on the target utterances, and per-class F1 / recall for Stage 1 vs final.

Part 2: context probe (CPU, minutes), on target utterances only
  Multinomial LR, cross-fitted leave-one-meeting-out on DEV, refit on all DEV, applied to TEST once.
  Its predictions replace the final system's on target utterances; everything else is unchanged.
    p0_base         seed-ensemble log-probs + one-hot final prediction      (recalibration control)
    p1_prev_dialog  p0 + previous utterances: predicted labels of the previous utterance and of the
                    last utterance by ANOTHER speaker, gap / overlap / length / '?'      (causal)
    p2_prev_prosody p1 + eGeMAPS of that previous other-speaker utterance  (preview of experiment 3)
    p3_spk_habit    p0 + the current speaker's earlier predicted labels in the meeting  (experiment 4)
    p4_all_causal   p0 + p1 + p2 + p3 blocks
    p5_prev_gold    p0 + GOLD labels of the previous utterances    (non-causal UPPER BOUND on what
                    dialogue context could add; never a system, only a ceiling)
  Contrasts (paired whole-meeting bootstrap): p1-p0, p2-p1, p3-p0, p4-p0, p5-p0, p0-final, p4-final.
  Reading: if p5-p0 is small, dialogue context cannot close the remaining gap and adding agents
  should stop; if p5-p0 is large but p1/p2 small, the information exists but needs a better
  causal estimate; p2-p1 > 0 on LOMO-DEV supports building the previous-speaker prosody agent.
  "Previous other-speaker utterance" = the latest earlier-starting utterance by another speaker that
  ended no later than the current utterance ends (so its features are available at decision time).
"""
from __future__ import annotations

import argparse
import json
import shlex
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import experiment_mrda_oracle_gap_diagnostics as g
import experiment_oracle_gap_attribution as att

SPLITS = ("DEV", "TEST")
SPLIT_KEY = {"DEV": "LOMO_DEV", "TEST": "TEST"}


# =============================================================================
# helpers
# =============================================================================

def align_system(z, key: str, ids: List[str]) -> np.ndarray:
    sid = [str(x) for x in z[f"{key}__ids"]]
    if sid == ids:
        return None  # identity
    pos = {u: i for i, u in enumerate(sid)}
    missing = [u for u in ids if u not in pos]
    if missing:
        raise SystemExit(f"{len(missing)} {key} utterances missing from --system-npz (e.g. {missing[:3]}).")
    return np.asarray([pos[u] for u in ids])


def gap_rows(split, cats, y, s1, mp, ens, fin):
    wrong = s1 != y
    any_member = (mp == y[:, None]).any(1)
    rep = wrong & any_member
    oracle_ok = ~wrong | any_member
    rows = []
    for name, m in cats.items():
        n = int(m.sum())
        r = int((m & rep).sum())
        e_fx, e_br = int((m & wrong & (ens == y)).sum()), int((m & ~wrong & (ens != y)).sum())
        f_fx, f_br = int((m & wrong & (fin == y)).sum()), int((m & ~wrong & (fin != y)).sum())
        f_wrong = m & (fin != y)
        rows.append({
            "split": split, "category": name, "n": n,
            "stage1_acc": float(np.mean(s1[m] == y[m])) if n else np.nan,
            "oracle_acc": float(np.mean(oracle_ok[m])) if n else np.nan,
            "final_acc": float(np.mean(fin[m] == y[m])) if n else np.nan,
            "stage1_errors": int((m & wrong).sum()), "oracle_repairable": r,
            "ensemble_net": e_fx - e_br, "final_fixes": f_fx, "final_breaks": f_br, "final_net": f_fx - f_br,
            "ensemble_share_captured": (e_fx - e_br) / max(1, r),
            "final_share_captured": (f_fx - f_br) / max(1, r),
            "final_fixes_beyond_oracle": int((m & wrong & ~any_member & (fin == y)).sum()),
            "final_errors": int(f_wrong.sum()),
            "final_still_repairable": int((f_wrong & any_member).sum()),
        })
    return rows


def context_blocks(rows: List[Any], ens_pred: np.ndarray, y: np.ndarray, L: int,
                   pros: Optional[np.ndarray], max_back: int = 60) -> Dict[str, np.ndarray]:
    """Causal context features per utterance (previous utterances in the same meeting/split)."""
    n = len(rows)
    prev_dialog = np.zeros((n, 2 * L + 7), np.float64)
    prev_gold = np.zeros((n, 2 * L + 2), np.float64)
    habit = np.zeros((n, L + 1), np.float64)
    P = pros.shape[1] if pros is not None else 0
    prev_pros = np.zeros((n, 2 * P), np.float64)
    for idx in att.ordered_meetings(rows).values():
        hist: Dict[str, Counter] = {}
        for p, i in enumerate(idx):
            e = rows[i]
            spk = att.speaker_of(e)
            s, t = att.times_of(e)
            # previous utterance (any speaker)
            if p > 0:
                j = idx[p - 1]
                prev_dialog[i, ens_pred[j]] = 1.0
                prev_gold[i, y[j]] = 1.0
                prev_gold[i, 2 * L] = 1.0
            # latest previous utterance by another speaker that ended by the end of this one
            k = None
            for q in range(p - 1, max(-1, p - 1 - max_back), -1):
                j = idx[q]
                if att.speaker_of(rows[j]) == spk:
                    continue
                sj, tj = att.times_of(rows[j])
                if t is not None and tj is not None and tj > t + 1e-6:
                    continue
                k = j
                imm = q == p - 1
                break
            if k is not None:
                sj, tj = att.times_of(rows[k])
                gap = (s - tj) if (s is not None and tj is not None) else 0.0
                txt = att.text_of(rows[k])
                prev_dialog[i, L + ens_pred[k]] = 1.0
                prev_dialog[i, 2 * L:] = [1.0, float(imm), np.clip(gap, -5, 10), float(gap < 0),
                                          float(gap > 1.0), np.log1p(len(txt.split())), float("?" in txt)]
                prev_gold[i, L + y[k]] = 1.0
                prev_gold[i, 2 * L + 1] = 1.0
                if P:
                    v = pros[k]
                    ok = np.isfinite(v)
                    prev_pros[i, :P] = np.where(ok, v, 0.0)
                    prev_pros[i, P:] = (~ok).astype(np.float64)
            elif P:
                prev_pros[i, P:] = 1.0
            # speaker habit: this speaker's earlier predicted labels in the meeting
            c = hist.get(spk)
            if c:
                tot = sum(c.values())
                for lab, v in c.items():
                    habit[i, lab] = v / tot
                habit[i, L] = np.log1p(tot)
            hist.setdefault(spk, Counter())[int(ens_pred[i])] += 1
    out = {"prev_dialog": prev_dialog, "prev_gold": prev_gold, "habit": habit}
    if P:
        out["prev_prosody"] = np.clip(prev_pros, -10, 10)
    return out


def lr_cross_fit(X_dev, y_dev, m_dev, X_test, L, C, max_iter):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def fit_predict(Xa, ya, Xb):
        sc = StandardScaler().fit(Xa)
        clf = LogisticRegression(C=C, max_iter=max_iter)
        clf.fit(sc.transform(Xa), ya)
        p = np.full((len(Xb), L), -1e9)
        p[:, clf.classes_] = clf.predict_log_proba(sc.transform(Xb))
        return p.argmax(1)

    oof = np.zeros(len(y_dev), np.int64)
    for m in np.unique(m_dev):
        te = m_dev == m
        oof[te] = fit_predict(X_dev[~te], y_dev[~te], X_dev[te])
    return oof, fit_predict(X_dev, y_dev, X_test)


# =============================================================================
# main
# =============================================================================

def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits, labels, ns = g.load_examples(args.data_path, args.history_size, args.no_progress,
                                         shlex.split(args.base_args))
    L = len(labels)
    l2i = {x: i for i, x in enumerate(labels)}
    ids = {s: [e.unique_id for e in splits[s]] for s in SPLITS}
    ys = {s: np.asarray([l2i[e.label] for e in splits[s]]) for s in SPLITS}
    meet = {s: np.asarray([e.meeting_id for e in splits[s]]) for s in SPLITS}

    # ---- predictions -----------------------------------------------------------------------
    s1_logits = att.load_logits(str(g.resolve_npz(args.stage1_npz)), ids, "Stage1")
    member_paths = [p for p in args.members.split(",") if p]
    if not member_paths:
        raise SystemExit("--members is required (oracle = Stage 1 + members).")
    mem = [att.load_logits(p, ids, p) for p in member_paths]
    z = np.load(args.system_npz, allow_pickle=False)
    if [str(x) for x in z["labels"]] != list(labels):
        raise SystemExit("--system-npz label inventory differs from the data loader.")
    s1, mp, ens_lp, ens, fin = {}, {}, {}, {}, {}
    for s in SPLITS:
        s1[s] = s1_logits[s].argmax(1)
        mp[s] = np.stack([m[s].argmax(1) for m in mem], 1)
        ens_lp[s] = np.mean([att.log_softmax(s1_logits[s])] + [att.log_softmax(m[s]) for m in mem], 0)
        ens[s] = ens_lp[s].argmax(1)
        key = SPLIT_KEY[s]
        if f"{key}__{args.final_system}" not in z.files:
            avail = sorted(k.split("__", 1)[1] for k in z.files if k.startswith(key + "__"))
            raise SystemExit(f"--final-system {args.final_system!r} not in --system-npz (available: {avail})")
        perm = align_system(z, key, ids[s])
        f = z[f"{key}__{args.final_system}"]
        fin[s] = f if perm is None else f[perm]
        yz = z[f"{key}__y"] if perm is None else z[f"{key}__y"][perm]
        if not np.array_equal(yz, ys[s]):
            raise SystemExit(f"{key}: gold labels in --system-npz differ from the loader.")
        if "ensemble" in [k.split("__", 1)[1] for k in z.files if k.startswith(key + "__")]:
            ze = z[f"{key}__ensemble"] if perm is None else z[f"{key}__ensemble"][perm]
            agree = float(np.mean(ze == ens[s]))
            if agree < 0.999:
                print(f"WARNING: {key} seed ensemble agrees with the final run's ensemble on only {agree:.2%} "
                      "-> check that --members/--stage1-npz match the final run.")

    # ---- flags (same definitions as experiment_oracle_gap_attribution.py / the agents) --------
    ttab = att.text_table(splits["TRAIN"])
    train_freq = Counter(e.label for e in splits["TRAIN"])
    flags: Dict[str, Dict[str, np.ndarray]] = {}
    for s in SPLITS:
        rows = splits[s]
        nt = [att.norm_text(att.text_of(e)) for e in rows]
        cnt = np.asarray([sum(ttab[t].values()) for t in nt])
        share = np.asarray([(max(ttab[t].values()) / sum(ttab[t].values())) if ttab[t] else 1.0 for t in nt])
        f = {"ambiguous_text": (cnt >= args.min_text_count) & (share < args.ambiguity_share),
             "short": np.asarray([len(att.text_of(e).split()) <= args.short_words for e in rows]),
             "rare_label": np.asarray([train_freq[e.label] < args.rare_train_count for e in rows]),
             "speaker_change": att.speaker_change_flags(rows)}
        offs = None if args.no_adjacency else att.ap_offsets(rows, ns, args.adjacency_field, args.long_range)
        if offs is not None:
            f["long_range_ap"] = offs == -1
        flags[s] = f
    target = {s: flags[s]["short"] | flags[s]["ambiguous_text"] for s in SPLITS}

    # ---- part 1: gap closure ----------------------------------------------------------------
    order = [c for c in args.cause_order.split(",") if c]
    gap, cause_rows, conf_rows, class_rows = [], [], [], []
    for s in SPLITS:
        split, y, f = SPLIT_KEY[s], ys[s], flags[s]
        cats = {"all": np.ones(len(y), bool), "target": target[s], **f}
        cats["none_of_the_above"] = ~np.any(np.stack(list(f.values()), 1), 1)
        gap += gap_rows(split, cats, y, s1[s], mp[s], ens[s], fin[s])

        cause = np.full(len(y), "other", dtype=object)
        for c in reversed([c for c in order if c in f]):
            cause[f[c]] = c
        fw, sw = fin[s] != y, s1[s] != y
        for c in [c for c in order if c in f] + ["other"]:
            m = cause == c
            cause_rows.append({"split": split, "cause": c, "n": int(m.sum()),
                               "stage1_errors": int((m & sw).sum()), "final_errors": int((m & fw).sum()),
                               "share_of_final_errors": float((m & fw).sum() / max(1, fw.sum())),
                               "final_error_rate": float(np.mean(fw[m])) if m.any() else np.nan})

        for scope, m in (("target", target[s]), ("non_target", ~target[s])):
            pairs = Counter(zip(y[m & fw].tolist(), fin[s][m & fw].tolist()))
            s1pairs = Counter(zip(y[m & sw].tolist(), s1[s][m & sw].tolist()))
            n_err = int((m & fw).sum())
            for (a, b), c in pairs.most_common(args.top_confusions):
                conf_rows.append({"split": split, "scope": scope, "gold": labels[a], "predicted": labels[b],
                                  "final_count": c, "share_of_scope_errors": c / max(1, n_err),
                                  "stage1_count": s1pairs.get((a, b), 0),
                                  "reverse_final_count": pairs.get((b, a), 0)})

        f1_s1 = g.per_class_f1(g.confusion(y, s1[s], L))
        f1_fin = g.per_class_f1(g.confusion(y, fin[s], L))
        for i, lab in enumerate(labels):
            m = y == i
            if not m.any():
                continue
            class_rows.append({"split": split, "label": lab, "train_support": train_freq[lab], "n": int(m.sum()),
                               "target_share": float(np.mean(target[s][m])),
                               "stage1_recall": float(np.mean(s1[s][m] == i)), "final_recall": float(np.mean(fin[s][m] == i)),
                               "stage1_f1": float(f1_s1[i]), "final_f1": float(f1_fin[i]),
                               "delta_f1": float(f1_fin[i] - f1_s1[i])})

    gap_df, cause_df = pd.DataFrame(gap), pd.DataFrame(cause_rows)
    conf_df, class_df = pd.DataFrame(conf_rows), pd.DataFrame(class_rows)
    gap_df.to_csv(args.output_dir / "final_gap_by_flag.csv", index=False)
    cause_df.to_csv(args.output_dir / "final_remaining_errors_by_cause.csv", index=False)
    conf_df.to_csv(args.output_dir / "final_remaining_confusions.csv", index=False)
    class_df.to_csv(args.output_dir / "final_per_class.csv", index=False)

    # ---- part 2: context probe ----------------------------------------------------------------
    probe_df = pd.DataFrame()
    if not args.no_probe:
        pros = {s: None for s in SPLITS}
        if args.prosody_npz:
            pz = np.load(args.prosody_npz, allow_pickle=False)
            index = {str(u): k for k, u in enumerate(pz["ids"])}
            Xp = pz["X"].astype(np.float64)
            # standardise with DEV statistics only (the probe never sees TRAIN or TEST statistics)
            for s in SPLITS:
                P = np.full((len(ids[s]), Xp.shape[1]), np.nan)
                hit = [(k, index[u]) for k, u in enumerate(ids[s]) if u in index]
                if hit:
                    rk, rp = zip(*hit)
                    P[list(rk)] = Xp[list(rp)]
                P[~np.isfinite(P)] = np.nan
                pros[s] = P
            mu, sd = np.nanmean(pros["DEV"], 0), np.nanstd(pros["DEV"], 0)
            keep = np.isfinite(mu) & (sd > 0)
            for s in SPLITS:
                pros[s] = (pros[s][:, keep] - mu[keep]) / sd[keep]
            print(f"Prosody for probe: {int(keep.sum())} features; coverage "
                  + ", ".join(f"{s} {np.isfinite(pros[s][:, 0]).mean():.1%}" for s in SPLITS))
        blocks = {s: context_blocks(splits[s], ens[s], ys[s], L, pros[s]) for s in SPLITS}
        for s in SPLITS:
            blocks[s]["base"] = np.hstack([ens_lp[s], np.eye(L)[fin[s]]])
        specs = {"p0_base": ["base"], "p1_prev_dialog": ["base", "prev_dialog"]}
        if "prev_prosody" in blocks["DEV"]:
            specs["p2_prev_prosody"] = ["base", "prev_dialog", "prev_prosody"]
        specs["p3_spk_habit"] = ["base", "habit"]
        specs["p4_all_causal"] = [b for b in ("base", "prev_dialog", "prev_prosody", "habit") if b in blocks["DEV"]]
        specs["p5_prev_gold"] = ["base", "prev_gold"]

        md, mt = target["DEV"], target["TEST"]
        preds = {"LOMO_DEV": {"final": fin["DEV"]}, "TEST": {"final": fin["TEST"]}}
        for name, bl in specs.items():
            Xd = np.hstack([blocks["DEV"][b] for b in bl])[md]
            Xt = np.hstack([blocks["TEST"][b] for b in bl])[mt]
            oof, tst = lr_cross_fit(Xd, ys["DEV"][md], meet["DEV"][md], Xt, L, args.probe_c, args.probe_max_iter)
            pd_, pt_ = fin["DEV"].copy(), fin["TEST"].copy()
            pd_[md], pt_[mt] = oof, tst
            preds["LOMO_DEV"][name], preds["TEST"][name] = pd_, pt_
            print(f"  probe {name:16s} features {Xd.shape[1]:4d}  done")
        rows = []
        pairs = [("p0_base", "p1_prev_dialog"), ("p1_prev_dialog", "p2_prev_prosody"), ("p0_base", "p3_spk_habit"),
                 ("p0_base", "p4_all_causal"), ("p0_base", "p5_prev_gold"), ("final", "p0_base"),
                 ("final", "p4_all_causal")]
        for split, sp in preds.items():
            s = "DEV" if split == "LOMO_DEV" else "TEST"
            y, m = ys[s], target[s]
            for name, p in sp.items():
                rows.append({"split": split, "kind": "system", "name": name, **g.metrics(y, p, L),
                             "target_accuracy": float(np.mean(p[m] == y[m]))})
            for a, b in pairs:
                if a in sp and b in sp:
                    bs = g.paired_meeting_bootstrap(y, sp[a], sp[b], meet[s], L, args.bootstrap_samples, args.bootstrap_seed)
                    rows.append({"split": split, "kind": "contrast", "name": f"{b} - {a}", **bs})
        probe_df = pd.DataFrame(rows)
        probe_df.to_csv(args.output_dir / "context_probe.csv", index=False)

    cfg = {"protocol": "final_gap_attribution_v1", "final_system": args.final_system,
           "system_npz": str(args.system_npz), "members": member_paths,
           "n_target": {s: int(target[s].sum()) for s in SPLITS},
           "args": {k: str(v) for k, v in vars(args).items()}}
    (args.output_dir / "final_gap_config.json").write_text(json.dumps(cfg, indent=2))

    # ---- report -------------------------------------------------------------------------------
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)
    show = gap_df.copy()
    for c in ("stage1_acc", "oracle_acc", "final_acc", "ensemble_share_captured", "final_share_captured"):
        show[c] = (show[c] * 100).round(1)
    print("\n=== Gap closure by flag (acc in %, share_captured = net repairs / oracle-repairable, in %) ===")
    print(show[["split", "category", "n", "stage1_acc", "final_acc", "oracle_acc", "oracle_repairable",
                "ensemble_net", "final_net", "ensemble_share_captured", "final_share_captured",
                "final_fixes_beyond_oracle", "final_errors", "final_still_repairable"]].to_string(index=False))
    print("\n=== Remaining final-system errors by primary cause ===")
    print(cause_df.round(3).to_string(index=False))
    print(f"\n=== Top remaining confusions on target utterances (TEST, gold -> predicted) ===")
    t = conf_df[(conf_df.split == "TEST") & (conf_df.scope == "target")].head(15)
    print(t[["gold", "predicted", "final_count", "share_of_scope_errors", "stage1_count",
             "reverse_final_count"]].round(3).to_string(index=False))
    if len(probe_df):
        print("\n=== Context probe (target utterances; LR cross-fitted LOMO on DEV, applied to TEST once) ===")
        for split in ("LOMO_DEV", "TEST"):
            print(f"-- {split}")
            for _, r in probe_df[(probe_df.split == split) & (probe_df.kind == "system")].iterrows():
                print(f"  {r['name']:16s} acc {100*r.accuracy:.2f}  macro-F1 {100*r.macro_f1:.2f}  "
                      f"target acc {100*r.target_accuracy:.2f}")
            for _, r in probe_df[(probe_df.split == split) & (probe_df.kind == "contrast")].iterrows():
                print(f"  {r['name']:34s} dAcc {100*r.delta_accuracy:+.2f} [{100*r.delta_accuracy_ci_low:.2f}, "
                      f"{100*r.delta_accuracy_ci_high:.2f}]  dMF1 {100*r.delta_macro_f1:+.2f} "
                      f"[{100*r.delta_macro_f1_ci_low:.2f}, {100*r.delta_macro_f1_ci_high:.2f}]")
    print(f"\nSaved to {args.output_dir}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-path", type=Path, default=Path("data/meetings_ICSI"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--history-size", type=int, default=45)
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--base-module", default=g.BASE_MODULE, help="AMI: experiment_ami_roberta_cascades")
    p.add_argument("--base-args", default="")
    p.add_argument("--stage1-npz", type=Path, required=True)
    p.add_argument("--members", required=True, help="Comma-separated seed predictions.npz (same as the final run).")
    p.add_argument("--system-npz", type=Path, required=True, help="system_predictions.npz of the final run.")
    p.add_argument("--final-system", default="ensemble+prosody_agent")
    p.add_argument("--prosody-npz", default=None)
    p.add_argument("--min-text-count", type=int, default=5)
    p.add_argument("--ambiguity-share", type=float, default=0.8)
    p.add_argument("--short-words", type=int, default=3)
    p.add_argument("--rare-train-count", type=int, default=200)
    p.add_argument("--long-range", type=int, default=45)
    p.add_argument("--adjacency-field", default="adjacency")
    p.add_argument("--no-adjacency", action="store_true")
    p.add_argument("--cause-order", default="long_range_ap,ambiguous_text,rare_label,short,speaker_change")
    p.add_argument("--top-confusions", type=int, default=25)
    p.add_argument("--no-probe", action="store_true")
    p.add_argument("--probe-c", type=float, default=0.5)
    p.add_argument("--probe-max-iter", type=int, default=500)
    p.add_argument("--bootstrap-samples", type=int, default=1000)
    p.add_argument("--bootstrap-seed", type=int, default=1729)
    return p


if __name__ == "__main__":
    main()
