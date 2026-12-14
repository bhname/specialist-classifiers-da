#!/usr/bin/env python3
"""Timing probe v2: a causal turn-timing agent for short / ambiguous utterances.

Question
--------
The gap attribution showed that short ambiguous responses ("yeah", "right", "okay": Backchannel
vs Accept vs Acknowledgement on MRDA; Backchannel vs Assess vs Stall on AMI) hold about 25-30 %
of the repairable errors, and that seed ensembles barely touch them. Words cannot decide these
labels. Does *turn timing* (overlap with the main speaker, duration, pauses, talk share) carry
the missing information?

Design (an agent trained on TRAIN, fused with Stage 1 on DEV/TEST)
-------------------------------------------------------------------
Target utterances  --target: short (<= --short-words) OR ambiguous text (default), short,
                   ambiguous, or all. Predictions outside the target set stay with the base.
Two agents, same learner (HistGradientBoosting), same TRAIN target utterances:
  text_agent    text identity (top-N normalised texts), n_words, '?' mark, speaker change,
                previous-utterance speaker/text identity                    (control)
  timing_agent  text_agent features + turn-timing features                  (treatment)
Timing features use only the current utterance and earlier speech (the agent decides when the
utterance ends), computed over ALL records of the meeting (labelled or not, every speaker):
  duration, words/sec, pause after the last speech of anyone / of another speaker,
  fraction of the utterance overlapped by other speakers, whether another speaker was already
  talking at the start (and for how long) and is still talking at the end, number of other
  speakers starting during it, gap since own last utterance, own previous duration,
  own talk share / active speakers / own utterance count in the last 30 s.
Fusion on target utterances:  log p_base(c) + w * log p_agent(c)
  (agent classes = frequent target labels + OTHER; OTHER mass is spread over the remaining
  labels in proportion to the base). w is chosen on DEV by accuracy (or --objective macro_f1):
  leave-one-meeting-out for LOMO-DEV, all DEV for TEST (TEST evaluated once).
Bases: stage1, and (with --members) the uniform Stage-1 + seed ensemble, so the agent is also
tested BEYOND the seeds.
Primary contrast:  base+timing_agent  vs  base+text_agent  (isolates the timing information).

Example
-------
  python experiment_timing_agent.py --data-path data/meetings_ICSI --output-dir results/mrda_timing_agent \
      --stage1-npz <stage1 cache npz> --members <seed1.npz>,<seed2.npz>,<seed3.npz>
"""
from __future__ import annotations

import argparse
import bisect
import json
import shlex
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import experiment_mrda_oracle_gap_diagnostics as g
import experiment_oracle_gap_attribution as att

SPLITS_ALL = ("TRAIN", "DEV", "TEST")
EVAL_SPLITS = ("DEV", "TEST")
TEXT_FEATURES = ("text_id", "n_words", "has_qmark", "speaker_change", "prev_text_id", "prev_n_words")
TIMING_FEATURES = ("log_duration", "words_per_sec", "pause_any", "pause_other", "overlap_frac_other",
                   "other_ongoing_at_start", "other_ongoing_elapsed", "other_still_at_end",
                   "n_other_starts_during", "gap_own_last", "own_prev_duration",
                   "talk_share_30s", "n_speakers_30s", "own_utts_30s")


# =============================================================================
# Meeting streams (all records, every speaker)
# =============================================================================

class Stream:
    """Speech intervals of one meeting, sorted by start."""

    def __init__(self, items: List[Tuple[float, float, str, str, str]]):
        items = sorted(items, key=lambda t: (t[0], t[1]))
        self.start = [t[0] for t in items]
        self.end = [t[1] for t in items]
        self.spk = [t[2] for t in items]
        self.text = [t[3] for t in items]
        self.rid = [t[4] for t in items]
        self.pos = {r: i for i, r in enumerate(self.rid) if r}
        self.key = {}
        for i, (s0, e0, sp) in enumerate(zip(self.start, self.end, self.spk)):
            self.key.setdefault((round(s0, 2), round(e0, 2), sp), i)
        self.max_len = max([e - s for s, e in zip(self.start, self.end)] or [0.0])


def raw_streams(ns: argparse.Namespace) -> Optional[Dict[str, Stream]]:
    """All records with valid times, keyed by meeting; record IDs follow base's ID scheme.

    Field names come from the base parser when it defines them (MRDA); otherwise the common
    names are used (AMI: meeting_id / starttime / endtime / speaker_id / text / id). The meeting
    falls back to the file name when a record carries no meeting field."""
    base = g.base
    if not hasattr(base, "extract_records"):
        return None
    f_meet = getattr(ns, "meeting_field", None) or "meeting_id"
    f_start = getattr(ns, "start_field", None) or "starttime"
    f_end = getattr(ns, "end_field", None) or "endtime"
    f_spk = getattr(ns, "speaker_field", None) or "speaker_id"
    f_text = getattr(ns, "text_field", None) or "text"
    f_id = getattr(ns, "id_field", None) or "id"
    data_path = Path(ns.data_path)
    files = [data_path] if data_path.is_file() else sorted(data_path.glob("*.json"))
    if not files:
        return None
    by: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for path in files:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        for r in base.extract_records(obj, path):
            mid = base.safe_str(r.get(f_meet)) or path.stem
            by[mid].append(r)
    out = {}
    for mid, records in by.items():
        records = sorted(records, key=lambda r: (base.safe_float(r.get(f_start), 0.0),
                                                 base.safe_float(r.get(f_end), 0.0),
                                                 base.safe_str(r.get(f_id), "")))
        items = []
        for idx, r in enumerate(records):
            s = base.safe_float(r.get(f_start), None)
            e = base.safe_float(r.get(f_end), None)
            if s is None or e is None or e < s:
                continue
            items.append((s, e, base.safe_str(r.get(f_spk), "UNK") or "UNK",
                          base.safe_str(r.get(f_text)), base.safe_str(r.get(f_id), f"{mid}_{idx}")))
        out[mid] = Stream(items)
    return out


def labelled_streams(splits: Dict[str, List[Any]]) -> Dict[str, Stream]:
    by: Dict[str, List[Tuple[float, float, str, str, str]]] = defaultdict(list)
    for rows in splits.values():
        for e in rows:
            s, t = att.times_of(e)
            if s is None or t is None or t < s:
                continue
            by[e.meeting_id].append((s, t, att.speaker_of(e), att.text_of(e), e.record_id))
    return {m: Stream(v) for m, v in by.items()}


# =============================================================================
# Features
# =============================================================================

def timing_row(st: Stream, i: int, window: float = 30.0) -> List[float]:
    s, e, spk = st.start[i], st.end[i], st.spk[i]
    dur = max(e - s, 0.0)
    n_words = max(1, len(st.text[i].split()))
    lo = bisect.bisect_left(st.start, s - max(window, st.max_len) - 1.0)
    hi = bisect.bisect_left(st.start, e)            # records starting before my end (causal at my end)
    last_end_any, last_end_other = None, None
    overlap, ongoing, ongoing_elapsed, still_at_end, n_other_starts = 0.0, 0.0, 0.0, 0.0, 0
    own_last_end, own_prev_dur, own_utts = None, 0.0, 0
    talk: Dict[str, float] = defaultdict(float)
    for j in range(lo, hi):
        if j == i:
            continue
        sj, ej_true, pj = st.start[j], st.end[j], st.spk[j]
        ej = min(ej_true, e)  # causal: at my end, speech still going is only known up to my end
        if sj <= s:  # started before (or with) me
            if pj == spk:
                if own_last_end is None or ej > own_last_end:
                    own_last_end, own_prev_dur = ej, ej - sj
                if sj >= s - window:
                    own_utts += 1
            else:
                last_end_other = ej if last_end_other is None else max(last_end_other, ej)
                if ej > s:
                    ongoing = 1.0
                    ongoing_elapsed = max(ongoing_elapsed, s - sj)
                    if ej_true > e:  # still talking when I stop: observable at my end
                        still_at_end = 1.0
            last_end_any = ej if last_end_any is None else max(last_end_any, ej)
            a, b = max(sj, s - window), min(ej, s)
            if b > a:
                talk[pj] += b - a
        elif pj != spk:
            n_other_starts += 1
        if pj != spk:
            overlap += max(0.0, min(ej, e) - max(sj, s))
    total = sum(talk.values())
    return [np.log1p(dur), min(n_words / max(dur, 0.1), 15.0),
            np.clip(s - last_end_any, -10, 30) if last_end_any is not None else 30.0,
            np.clip(s - last_end_other, -10, 30) if last_end_other is not None else 30.0,
            min(overlap / max(dur, 0.05), 3.0), ongoing, min(ongoing_elapsed, 60.0), still_at_end,
            float(n_other_starts), np.clip(s - own_last_end, -10, 120) if own_last_end is not None else 120.0,
            min(own_prev_dur, 30.0), talk[spk] / total if total > 0 else 0.0,
            float(sum(v > 0 for v in talk.values())), float(own_utts)]


def build_features(rows: Sequence[Any], streams: Dict[str, Stream], text_vocab: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray, int]:
    other = len(text_vocab)
    T = np.zeros((len(rows), len(TEXT_FEATURES)))
    M = np.zeros((len(rows), len(TIMING_FEATURES)))
    missing = 0
    for k, e in enumerate(rows):
        st = streams.get(e.meeting_id)
        i = st.pos.get(e.record_id) if st is not None else None
        if i is None and st is not None:  # IDs differ between loader and raw file: match by time + speaker
            s0, e0 = att.times_of(e)
            if s0 is not None and e0 is not None:
                i = st.key.get((round(s0, 2), round(e0, 2), att.speaker_of(e)))
        text = att.text_of(e)
        nt = att.norm_text(text)
        if i is None:
            missing += 1
            T[k] = [text_vocab.get(nt, other), len(text.split()), float("?" in text), 0.0, other, 0.0]
            continue
        prev = i - 1
        while prev >= 0 and st.start[prev] == st.start[i] and st.spk[prev] == st.spk[i]:
            prev -= 1
        if prev >= 0:
            ptxt = st.text[prev]
            T[k] = [text_vocab.get(nt, other), len(text.split()), float("?" in text),
                    float(st.spk[prev] != st.spk[i]), text_vocab.get(att.norm_text(ptxt), other), len(ptxt.split())]
        else:
            T[k] = [text_vocab.get(nt, other), len(text.split()), float("?" in text), 0.0, other, 0.0]
        M[k] = timing_row(st, i)
    return T, M, missing


CTX_FEATURES = ("ctx_has_prev_other", "ctx_prev_other_immediate", "ctx_gap_prev_other", "ctx_prev_other_dur",
                "ctx_prev_other_n_words", "ctx_prev_other_qmark", "ctx_prev_other_text_id",
                "ctx_n_other_turns_since_own")
CTX_CAT = (6,)  # ctx_prev_other_text_id


def context_features(rows: Sequence[Any], P: np.ndarray, vocab: Dict[str, int], y: np.ndarray, L: int,
                     style_texts: Sequence[str], short_words: int, max_back: int = 60):
    """Context blocks for the context agents (--context-agents), from the labelled utterances of one split.

    C  previous OTHER-speaker turn: the latest earlier-starting utterance by another speaker that ended
       no later than the current utterance ends (available when the agent decides): presence, adjacency,
       gap, duration, length, '?', text identity, + its prosody (P row, NaN when absent).      causal
    S  speaker style so far in the meeting (no labels): own earlier utterance count, share of short
       utterances, mean length, share of the meeting's words, rate of each frequent short text
       (style_texts, e.g. "yeah", "uh-huh", "right").                                        causal
    G  GOLD labels of the previous utterance and of the previous other-speaker turn.   ceiling only
    """
    n = len(rows)
    other_txt, none_txt = len(vocab), len(vocab) + 1
    nP = P.shape[1]
    C = np.zeros((n, len(CTX_FEATURES)))
    C[:, 6] = none_txt
    CP = np.full((n, nP), np.nan)
    S = np.zeros((n, 5 + len(style_texts)))
    G = np.full((n, 2), float(L))
    sidx = {t: k for k, t in enumerate(style_texts)}
    for idx in att.ordered_meetings(rows).values():
        words_by: Dict[str, float] = defaultdict(float)
        st_by: Dict[str, np.ndarray] = {}
        own_last_pos: Dict[str, int] = {}
        done: List[Tuple[float, str, int, str]] = []  # (end, speaker, n_words, norm text) of earlier utterances
        for p, i in enumerate(idx):
            e = rows[i]
            spk = att.speaker_of(e)
            s, t = att.times_of(e)
            if p > 0:
                G[i, 0] = y[idx[p - 1]]
            k = None
            for q in range(p - 1, max(-1, p - 1 - max_back), -1):
                j = idx[q]
                if att.speaker_of(rows[j]) == spk:
                    continue
                sj, tj = att.times_of(rows[j])
                if t is not None and tj is not None and tj > t + 1e-6:
                    continue
                k, imm = j, q == p - 1
                break
            if k is not None:
                sj, tj = att.times_of(rows[k])
                txt = att.text_of(rows[k])
                gap = (s - tj) if (s is not None and tj is not None) else 0.0
                dur = (tj - sj) if (sj is not None and tj is not None) else 0.0
                n_since = p - 1 - own_last_pos.get(spk, -1) if spk in own_last_pos else p
                C[i] = [1.0, float(imm), np.clip(gap, -10, 30), min(max(dur, 0.0), 30.0), len(txt.split()),
                        float("?" in txt), vocab.get(att.norm_text(txt), other_txt), min(n_since, 50)]
                CP[i] = P[k]
                G[i, 1] = y[k]
            # speaker style from this speaker's earlier utterances that have ended by now
            stats = np.zeros(5 + len(style_texts))
            tot_words = 0.0
            for (tj, pj, nw, nt) in done:
                if t is not None and tj is not None and tj > t + 1e-6:
                    continue
                tot_words += nw
                if pj != spk:
                    continue
                stats[0] += 1
                stats[1] += nw <= short_words
                stats[2] += nw
                stats[3] += nw
                if nt in sidx:
                    stats[5 + sidx[nt]] += 1
            if stats[0] > 0:
                cnt = stats[0]
                S[i] = np.concatenate([[np.log1p(cnt), stats[1] / cnt, stats[2] / cnt,
                                        stats[3] / max(tot_words, 1.0), 1.0], stats[5:] / cnt])
            txt_i = att.text_of(e)
            done.append((t, spk, len(txt_i.split()), att.norm_text(txt_i)))
            if len(done) > 400:  # bounded memory; style uses the recent ~400 utterances of the meeting
                done.pop(0)
            own_last_pos[spk] = p
    return np.hstack([C, CP]), S, G


# =============================================================================
# Agent, fusion, selection
# =============================================================================

from sklearn.base import BaseEstimator, ClassifierMixin


class SeedAveragedAgent(ClassifierMixin, BaseEstimator):
    """Average of the class probabilities of agents trained with different seeds (one agent)."""

    def __init__(self, clfs):
        self.clfs = clfs
        self.classes_ = np.unique(np.concatenate([c.classes_ for c in clfs]))

    def fit(self, X, y):  # sklearn API compatibility (permutation_importance); already fitted
        return self

    def predict_proba(self, X):
        out = np.zeros((len(X), len(self.classes_)))
        for c in self.clfs:
            out[:, np.searchsorted(self.classes_, c.classes_)] += c.predict_proba(X)
        return out / len(self.clfs)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def feature_group(name: str) -> str:
    """Feature group for grouped importance; eGeMAPS names are mapped by acoustic family."""
    if name in TEXT_FEATURES:
        return "text"
    if name in TIMING_FEATURES:
        return "timing"
    if name.startswith("wavlm_"):
        return "wavlm"
    n = name.split("__")[0]
    if "loudness" in n or "equivalentSoundLevel" in n:
        return "loudness"
    if n.startswith("F0semitone"):
        return "pitch"
    if any(k in n for k in ("jitter", "shimmer", "HNR", "H1-H2", "H1-A3")):
        return "voice_quality"
    if n[:2] in ("F1", "F2", "F3") and any(k in n for k in ("frequency", "bandwidth", "amplitude")):
        return "formants"
    if "Voiced" in n or "Unvoiced" in n:
        return "rhythm"
    return "spectral"   # MFCC, alpha ratio, Hammarberg index, spectral slopes, spectral flux


def fit_agent(X, y, seed, max_iter, cat_cols):
    """seed: int, or a list of ints -> one agent whose probabilities average the per-seed agents."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    seeds = list(seed) if isinstance(seed, (list, tuple)) else [seed]
    clfs = []
    t0 = time.perf_counter()
    for sd in seeds:
        clf = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.08, max_leaf_nodes=31,
                                             l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                             n_iter_no_change=20, categorical_features=cat_cols, random_state=sd)
        clf.fit(X, y)
        clfs.append(clf)
    FIT_LOG.append({"train_rows": int(X.shape[0]), "n_features": int(X.shape[1]), "n_seeds": len(seeds),
                    "fit_seconds": time.perf_counter() - t0})
    return clfs[0] if len(clfs) == 1 else SeedAveragedAgent(clfs)


FIT_LOG: List[Dict[str, Any]] = []   # one entry per fit_agent call, in agent-creation order


def model_size(clf) -> Dict[str, int]:
    """Trees and nodes of a (seed-averaged) HistGradientBoosting agent."""
    clfs = getattr(clf, "clfs", [clf])
    trees = sum(len(it) for c in clfs for it in c._predictors)
    nodes = sum(len(t.nodes) for c in clfs for it in c._predictors for t in it)
    return {"trees": int(trees), "nodes": int(nodes)}


def agent_full_logp(clf, X, classes_k: List[int], base_logp: np.ndarray) -> np.ndarray:
    """Agent log-probs over all labels; OTHER mass spread over non-agent labels like the base."""
    n, L = base_logp.shape
    pk = np.full((n, len(classes_k) + 1), 1e-9)
    pk[:, clf.classes_] = clf.predict_proba(X)
    pk /= pk.sum(1, keepdims=True)
    out = np.zeros((n, L))
    in_k = np.zeros(L, bool)
    in_k[classes_k] = True
    out[:, classes_k] = pk[:, :len(classes_k)]
    pb = np.exp(base_logp - base_logp.max(1, keepdims=True))
    pb_rest = pb * (~in_k)
    pb_rest /= np.maximum(pb_rest.sum(1, keepdims=True), 1e-12)
    out += pk[:, [len(classes_k)]] * pb_rest
    return np.log(np.clip(out, 1e-12, 1.0))


def fused_pred(base_logp, agent_logp, mask, w):
    score = base_logp.copy()
    score[mask] = base_logp[mask] + w * agent_logp[mask]
    return score.argmax(1)


MF1_BUDGET = 0.0  # pp of macro-F1 the fusion may lose on the selection data (objective acc_at_mf1)


def select_w(y, base_logp, agent_logp, mask, L, grid, objective):
    """accuracy | macro_f1 | acc_at_mf1 (max accuracy s.t. macro-F1 >= base macro-F1 - MF1_BUDGET)."""
    ms = [g.metrics(y, fused_pred(base_logp, agent_logp, mask, w), L) for w in grid]
    if objective == "macro_f1":
        vals = [m["macro_f1"] for m in ms]
    elif objective == "acc_at_mf1":
        ref = g.metrics(y, base_logp.argmax(1), L)["macro_f1"] - MF1_BUDGET / 100.0
        vals = [m["accuracy"] if m["macro_f1"] >= ref - 1e-12 else -1.0 for m in ms]
        if max(vals) < 0:
            return 0.0
    else:
        vals = [m["accuracy"] for m in ms]
    return grid[int(np.argmax(vals))]  # first max = smallest w on ties


def lomo_predictions(y, meetings, base_logp, agent_logp, mask, L, grid, objective):
    pred = np.zeros(len(y), np.int64)
    chosen = {}
    for m in np.unique(meetings):
        te = meetings == m
        w = select_w(y[~te], base_logp[~te], agent_logp[~te], mask[~te], L, grid, objective)
        chosen[str(m)] = w
        pred[te] = fused_pred(base_logp[te], agent_logp[te], mask[te], w)
    return pred, chosen


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    args = build_parser().parse_args()
    args.base_argv = shlex.split(args.base_args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    global MF1_BUDGET
    MF1_BUDGET = args.mf1_budget
    splits, labels, ns = g.load_examples(args.data_path, args.history_size, args.no_progress, args.base_argv)
    L = len(labels)
    l2i = {x: i for i, x in enumerate(labels)}
    ys = {s: np.asarray([l2i[e.label] for e in splits[s]]) for s in SPLITS_ALL}
    meet = {s: np.asarray([e.meeting_id for e in splits[s]]) for s in EVAL_SPLITS}
    ids = {s: [e.unique_id for e in splits[s]] for s in EVAL_SPLITS}

    # ---- streams & features --------------------------------------------------------------
    streams, source = None, "labelled examples"
    if not args.labelled_stream_only:
        try:
            streams = raw_streams(ns)
            source = "all raw records" if streams is not None else source
        except Exception as exc:
            print(f"NOTE: raw records unavailable ({type(exc).__name__}: {exc}); using labelled examples.")
            streams = None
    if streams is None:
        streams = labelled_streams(splits)
    train_texts = Counter(att.norm_text(att.text_of(e)) for e in splits["TRAIN"])
    vocab = {t: i for i, (t, _) in enumerate(train_texts.most_common(args.top_texts))}
    def all_features(streams_):
        f, c, miss_rate = {}, {}, 0.0
        for s in SPLITS_ALL:
            T, M, miss = build_features(splits[s], streams_, vocab)
            f[s], c[s] = (T, M), 1 - miss / max(1, len(splits[s]))
            miss_rate = max(miss_rate, miss / max(1, len(splits[s])))
        return f, c, miss_rate

    feats, cover, miss_rate = all_features(streams)
    if miss_rate > 0.05 and source == "all raw records":
        print(f"NOTE: {miss_rate:.1%} of a split not found in raw records; falling back to labelled examples.")
        streams, source = labelled_streams(splits), "labelled examples"
        feats, cover, _ = all_features(streams)
    print(f"Timing stream: {source}; coverage " + ", ".join(f"{s} {cover[s]:.1%}" for s in SPLITS_ALL))

    # ---- optional prosody features (extract_prosody_features.py) -------------------------------
    prosody_names: List[str] = []
    if args.prosody_npz:
        pz = np.load(args.prosody_npz, allow_pickle=False)
        p_ids, p_X, prosody_names = [str(x) for x in pz["ids"]], pz["X"].astype(np.float64), [str(x) for x in pz["names"]]
        index = {u: i for i, u in enumerate(p_ids)}
        for s in SPLITS_ALL:
            P = np.full((len(splits[s]), p_X.shape[1]), np.nan)
            hit = [(k, index[e.unique_id]) for k, e in enumerate(splits[s]) if e.unique_id in index]
            if hit:
                rk, rp = zip(*hit)
                P[list(rk)] = p_X[list(rp)]
            cover[f"{s}_prosody"] = len(hit) / max(1, len(splits[s]))
            feats[s] = (feats[s][0], feats[s][1], P)
        # drop features with no finite TRAIN value (e.g. a z-score whose speaker std is always 0)
        Ptr_all = feats["TRAIN"][2]
        Ptr_all[~np.isfinite(Ptr_all)] = np.nan
        keep = np.isfinite(Ptr_all).any(0)
        if not keep.all():
            print(f"NOTE: dropping {int((~keep).sum())} prosody features without finite TRAIN values")
        prosody_names = [n for n, k in zip(prosody_names, keep) if k]
        for s in SPLITS_ALL:
            P = feats[s][2][:, keep]
            P[~np.isfinite(P)] = np.nan
            feats[s] = (feats[s][0], feats[s][1], P)
        print("Prosody coverage " + ", ".join(f"{s} {cover[s + '_prosody']:.1%}" for s in SPLITS_ALL)
              + f"; {len(prosody_names)} features")
        wraw = {}
        if "W" in pz.files and not args.no_wavlm:
            p_W = pz["W"].astype(np.float32)
            for s in SPLITS_ALL:
                Wm = np.full((len(splits[s]), p_W.shape[1]), np.nan, np.float32)
                hit = [(k, index[e.unique_id]) for k, e in enumerate(splits[s]) if e.unique_id in index]
                if hit:
                    rk, rp = zip(*hit)
                    Wm[list(rk)] = p_W[list(rp)]
                wraw[s] = Wm
    else:
        wraw = {}
        for s in SPLITS_ALL:
            feats[s] = (feats[s][0], feats[s][1], np.zeros((len(splits[s]), 0)))

    # ---- target utterances -----------------------------------------------------------------
    ttab = att.text_table(splits["TRAIN"])

    def target_parts(rows):
        nt = [att.norm_text(att.text_of(e)) for e in rows]
        cnt = np.asarray([sum(ttab[t].values()) for t in nt])
        share = np.asarray([(max(ttab[t].values()) / sum(ttab[t].values())) if ttab[t] else 1.0 for t in nt])
        amb = (cnt >= args.min_text_count) & (share < args.ambiguity_share)
        short = np.asarray([len(att.text_of(e).split()) <= args.short_words for e in rows])
        return short, amb

    def target_mask(rows):
        short, amb = target_parts(rows)
        return {"short_or_ambiguous": short | amb, "short": short, "ambiguous": amb,
                "all": np.ones(len(rows), bool)}[args.target]

    masks = {s: target_mask(splits[s]) for s in SPLITS_ALL}

    # ---- optional WavLM embeddings: standardise + PCA fitted on TRAIN target utterances only ------
    wavlm_names: List[str] = []
    if wraw:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        Wtr = wraw["TRAIN"][masks["TRAIN"]]
        ok = np.isfinite(Wtr).all(1)
        sc = StandardScaler().fit(Wtr[ok])
        pca = PCA(n_components=min(args.wavlm_pca, Wtr.shape[1]), random_state=args.seed).fit(sc.transform(Wtr[ok]))
        wavlm_names = [f"wavlm_pc{i + 1}" for i in range(pca.n_components_)]
        for s in SPLITS_ALL:
            Z = np.full((len(splits[s]), pca.n_components_), np.nan)
            good = np.isfinite(wraw[s]).all(1)
            if good.any():
                Z[good] = pca.transform(sc.transform(wraw[s][good]))
            feats[s] = (*feats[s][:3], Z)
        print(f"WavLM: {Wtr.shape[1]}-dim -> PCA {pca.n_components_} "
              f"(explained {pca.explained_variance_ratio_.sum():.1%}); coverage "
              + ", ".join(f"{s} {np.isfinite(wraw[s][:, 0]).mean():.1%}" for s in SPLITS_ALL))
    else:
        for s in SPLITS_ALL:
            feats[s] = (*feats[s][:3], np.zeros((len(splits[s]), 0)))

    # ---- optional context blocks (--context-agents) ----------------------------------------------
    if args.context_agents:
        if not prosody_names:
            raise SystemExit("--context-agents needs --prosody-npz (the context agents extend the prosody agent).")
        style_texts = [t for t, _ in train_texts.most_common() if t and len(t.split()) <= args.short_words][:args.style_texts]
        print("Speaker-style texts: " + ", ".join(repr(t) for t in style_texts))
        for s in SPLITS_ALL:
            Cx, Sx, Gx = context_features(splits[s], feats[s][2], vocab, ys[s], L, style_texts, args.short_words)
            feats[s] = (*feats[s][:4], Cx, Sx, Gx)
        print("Context: previous other-speaker turn found for " + ", ".join(
            f"{s} {np.mean(feats[s][4][masks[s], 0]):.1%}" for s in SPLITS_ALL) + " of target utterances")

    # ---- agents (TRAIN target utterances) -----------------------------------------------------
    ytr = ys["TRAIN"][masks["TRAIN"]]
    freq = Counter(ytr.tolist())
    classes_k = sorted(c for c, n in freq.items() if n >= args.min_class_count)
    kmap = {c: i for i, c in enumerate(classes_k)}
    ytr_k = np.asarray([kmap.get(c, len(classes_k)) for c in ytr])
    tr = [x[masks["TRAIN"]] for x in feats["TRAIN"]]
    Ttr, Mtr, Ptr, Wtr_ = tr[:4]
    cat_text = [0, 4]  # text_id, prev_text_id
    agent_seeds = args.agent_seeds if args.agent_seeds else args.seed
    agents = {
        "text_agent": (fit_agent(Ttr, ytr_k, agent_seeds, args.max_iter, cat_text), lambda T, M, P, W, *_: T),
        "timing_agent": (fit_agent(np.hstack([Ttr, Mtr]), ytr_k, agent_seeds, args.max_iter, cat_text),
                         lambda T, M, P, W, *_: np.hstack([T, M])),
    }
    if prosody_names:
        agents["prosody_agent"] = (fit_agent(np.hstack([Ttr, Mtr, Ptr]), ytr_k, agent_seeds, args.max_iter, cat_text),
                                   lambda T, M, P, W, *_: np.hstack([T, M, P]))
    if prosody_names and args.prosody_subsets:
        # ablation agents: text + timing + ONE acoustic family (or a '+'-joined set), same learner and data
        for spec in args.prosody_subsets:
            # tokens: a family (loudness), a family restricted to raw / speaker-normalised features
            # (loudness:raw, loudness:spkz), or 'spkz' for all causal speaker-normalised features
            def _keep(n, tok):
                fam, _, kind = tok.partition(":")
                if fam == "spkz":
                    return "__spkz" in n
                if feature_group(n) != fam:
                    return False
                return True if not kind else (("__spkz" in n) == (kind == "spkz"))
            fams = spec.split("+")
            cols = [j for j, n in enumerate(prosody_names) if any(_keep(n, t) for t in fams)]
            if not cols:
                raise SystemExit(f"--prosody-subsets {spec}: no prosody feature in groups {fams}")
            agents[f"{spec.replace('+', '_').replace(':', '_')}_agent"] = (
                fit_agent(np.hstack([Ttr, Mtr, Ptr[:, cols]]), ytr_k, agent_seeds, args.max_iter, cat_text),
                (lambda c: (lambda T, M, P, W, *_: np.hstack([T, M, P[:, c]])))(cols))
            print(f"ablation agent {spec}: {len(cols)} acoustic features")
    if wavlm_names:
        agents["wavlm_agent"] = (fit_agent(np.hstack([Ttr, Mtr, Ptr, Wtr_]), ytr_k, agent_seeds, args.max_iter, cat_text),
                                 lambda T, M, P, W, *_: np.hstack([T, M, P, W]))
    if args.context_agents:
        # every context agent = prosody-agent features + one context block (nested, same learner and data)
        Ctr, Str, Gtr = tr[4:7]
        off = Ttr.shape[1] + Mtr.shape[1] + Ptr.shape[1]
        nC = len(CTX_FEATURES)
        cat_ctx = cat_text + [off + c for c in CTX_CAT]
        agents["ctx_turn_agent"] = (fit_agent(np.hstack([Ttr, Mtr, Ptr, Ctr[:, :nC]]), ytr_k, agent_seeds, args.max_iter, cat_ctx),
                                    lambda T, M, P, W, C, S, G: np.hstack([T, M, P, C[:, :nC]]))
        agents["ctx_prosody_agent"] = (fit_agent(np.hstack([Ttr, Mtr, Ptr, Ctr]), ytr_k, agent_seeds, args.max_iter, cat_ctx),
                                       lambda T, M, P, W, C, S, G: np.hstack([T, M, P, C]))
        agents["spk_style_agent"] = (fit_agent(np.hstack([Ttr, Mtr, Ptr, Str]), ytr_k, agent_seeds, args.max_iter, cat_text),
                                     lambda T, M, P, W, C, S, G: np.hstack([T, M, P, S]))
        agents["ctx_gold_agent"] = (fit_agent(np.hstack([Ttr, Mtr, Ptr, Gtr]), ytr_k, agent_seeds, args.max_iter,
                                              cat_text + [off, off + 1]),
                                    lambda T, M, P, W, C, S, G: np.hstack([T, M, P, G]))
    print(f"Agents trained on {int(masks['TRAIN'].sum())} TRAIN target utterances; "
          f"{len(classes_k)} agent classes + OTHER")

    # ---- bases -------------------------------------------------------------------------------
    s1 = att.load_logits(str(g.resolve_npz(args.stage1_npz)), ids, "Stage1")
    bases = {"stage1": {s: att.log_softmax(s1[s]) for s in EVAL_SPLITS}}
    member_paths = [p for p in args.members.split(",") if p] if args.members else []
    if member_paths:
        mem = [att.load_logits(p, ids, p) for p in member_paths]
        bases["ensemble"] = {s: np.mean([att.log_softmax(s1[s])] + [att.log_softmax(m[s]) for m in mem], 0)
                             for s in EVAL_SPLITS}

    grid = [float(x) for x in args.weight_grid]
    agent_lp: Dict[Tuple[str, str, str], np.ndarray] = {}
    for bname, blp in bases.items():
        for aname, (clf, fx) in agents.items():
            for s in EVAL_SPLITS:
                alp = np.zeros_like(blp[s])
                m = masks[s]
                alp[m] = agent_full_logp(clf, fx(*feats[s])[m], classes_k, blp[s][m])
                if not args.no_protect_rare:
                    # the agent never models labels outside its class set (rare labels -> OTHER); when the base
                    # predicts such a label, leave the prediction alone (zero agent term = unchanged argmax)
                    alp[~np.isin(blp[s].argmax(1), classes_k)] = 0.0
                agent_lp[(bname, aname, s)] = alp

    # ---- optional: save base and agent log-probabilities for post-hoc analyses (--save-logp) -----------
    # Agent log-probs are computed for ALL DEV/TEST utterances (not only targets), with the same rare-label
    # protection as above; on target utterances they equal agent_lp exactly (the agent is row-wise).
    if args.save_logp:
        out = {"labels": np.asarray(labels), "classes_k": np.asarray(classes_k, np.int64),
               "target": np.asarray(args.target)}
        for s in EVAL_SPLITS:
            short, amb = target_parts(splits[s])
            out[f"{s}__y"], out[f"{s}__meetings"] = ys[s], meet[s].astype(str)
            out[f"{s}__ids"] = np.asarray(ids[s]).astype(str)
            out[f"{s}__mask"], out[f"{s}__short"], out[f"{s}__ambiguous"] = masks[s], short, amb
            for bname, blp in bases.items():
                out[f"{s}__base__{bname}"] = blp[s]
                for aname in ("text_agent", "timing_agent", "prosody_agent"):
                    if aname not in agents:
                        continue
                    clf, fx = agents[aname]
                    alp = agent_full_logp(clf, fx(*feats[s]), classes_k, blp[s])
                    if not args.no_protect_rare:
                        alp[~np.isin(blp[s].argmax(1), classes_k)] = 0.0
                    assert np.allclose(alp[masks[s]], agent_lp[(bname, aname, s)][masks[s]])
                    out[f"{s}__agent__{bname}__{aname}"] = alp
        Path(args.save_logp).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_logp, **out)
        print(f"Saved base/agent log-probabilities to {args.save_logp}")

    rows, contrasts, choices, classes_out, standalone = [], [], [], [], []
    saved: Dict[str, np.ndarray] = {}
    for bname, blp in bases.items():
        for split in ("LOMO_DEV", "TEST"):
            s = "DEV" if split == "LOMO_DEV" else "TEST"
            y, mask = ys[s], masks[s]
            sys_preds = {bname: blp[s].argmax(1)}
            for aname in agents:
                alp = agent_lp[(bname, aname, s)]
                if split == "LOMO_DEV":
                    p, chosen = lomo_predictions(y, meet[s], blp[s], alp, mask, L, grid, args.objective)
                    choices += [{"base": bname, "agent": aname, "held_out_meeting": m, "w": w} for m, w in chosen.items()]
                else:
                    w = select_w(ys["DEV"], blp["DEV"], agent_lp[(bname, aname, "DEV")], masks["DEV"], L, grid, args.objective)
                    choices.append({"base": bname, "agent": aname, "held_out_meeting": "ALL_DEV->TEST", "w": w})
                    p = fused_pred(blp[s], alp, mask, w)
                sys_preds[f"{bname}+{aname}"] = p
                if bname == "stage1":
                    ak = alp[mask].argmax(1)
                    standalone.append({"split": split, "agent": aname, "target_n": int(mask.sum()),
                                       "agent_accuracy_on_target": float(np.mean(ak == y[mask])),
                                       "stage1_accuracy_on_target": float(np.mean(blp[s][mask].argmax(1) == y[mask]))})
            saved[f"{split}__y"] = y
            saved[f"{split}__meetings"] = meet[s]
            saved[f"{split}__ids"] = np.asarray(ids[s])
            for name, p in sys_preds.items():
                saved[f"{split}__{name}"] = p
            for name, p in sys_preds.items():
                rows.append({"split": split, "base": bname, "system": name, **g.metrics(y, p, L),
                             "target_accuracy": float(np.mean(p[mask] == y[mask])),
                             "target_macro_f1": g.metrics(y[mask], p[mask], L)["macro_f1"]})
                cf = g.per_class_f1(g.confusion(y, p, L))
                classes_out += [{"split": split, "system": name, "label": labels[i], "f1": cf[i],
                                 "support": int(np.sum(y == i))} for i in range(L)]
            pairs = [(f"{bname}+text_agent", f"{bname}+timing_agent", "PRIMARY timing vs text"),
                     (bname, f"{bname}+timing_agent", "timing agent vs base"),
                     (bname, f"{bname}+text_agent", "text agent vs base")]
            if "prosody_agent" in agents:
                pairs = [(f"{bname}+timing_agent", f"{bname}+prosody_agent", "PRIMARY prosody vs timing"),
                         (bname, f"{bname}+prosody_agent", "prosody agent vs base")] + pairs
            for spec in (args.prosody_subsets or []) if "prosody_agent" in agents else []:
                an = f"{bname}+{spec.replace('+', '_').replace(':', '_')}_agent"
                pairs = [(f"{bname}+timing_agent", an, f"ABL {spec} vs timing"),
                         (an, f"{bname}+prosody_agent", f"ABL full eGeMAPS vs {spec}"),
                         (bname, an, f"ABL {spec} agent vs base")] + pairs
            if "wavlm_agent" in agents:
                pairs = [(f"{bname}+prosody_agent", f"{bname}+wavlm_agent", "PRIMARY wavlm vs prosody"),
                         (f"{bname}+timing_agent", f"{bname}+wavlm_agent", "wavlm vs timing"),
                         (bname, f"{bname}+wavlm_agent", "wavlm agent vs base")] + pairs
            if "ctx_prosody_agent" in agents:
                pr = f"{bname}+prosody_agent"
                pairs = [(pr, f"{bname}+ctx_gold_agent", "CEILING ctx_gold vs prosody"),
                         (pr, f"{bname}+ctx_prosody_agent", "PRIMARY ctx_prosody vs prosody"),
                         (pr, f"{bname}+ctx_turn_agent", "ctx_turn vs prosody"),
                         (f"{bname}+ctx_turn_agent", f"{bname}+ctx_prosody_agent", "ctx_prosody vs ctx_turn"),
                         (pr, f"{bname}+spk_style_agent", "PRIMARY spk_style vs prosody")] + pairs
            for a, b, kind in pairs:
                bs = g.paired_meeting_bootstrap(y, sys_preds[a], sys_preds[b], meet[s], L,
                                                args.bootstrap_samples, args.bootstrap_seed)
                contrasts.append({"split": split, "base": bname, "contrast": kind, "treatment": b, "control": a, **bs})

    pd.DataFrame(rows).to_csv(args.output_dir / "timing_agent_systems.csv", index=False)
    np.savez_compressed(args.output_dir / "system_predictions.npz", labels=np.asarray(labels), **saved)
    cdf = pd.DataFrame(contrasts)
    cdf.to_csv(args.output_dir / "timing_agent_contrasts.csv", index=False)
    pd.DataFrame(choices).to_csv(args.output_dir / "timing_agent_weights.csv", index=False)
    pd.DataFrame(standalone).to_csv(args.output_dir / "timing_agent_standalone.csv", index=False)
    pcf = pd.DataFrame(classes_out)
    piv = pcf.pivot_table(index=["split", "label", "support"], columns="system", values="f1").reset_index()
    piv.to_csv(args.output_dir / "timing_agent_per_class_f1.csv", index=False)

    # permutation importance of timing features on DEV target utterances (timing agent)
    if not args.no_importance:
        from sklearn.inspection import permutation_importance
        top = next(a for a in ("wavlm_agent", "prosody_agent", "timing_agent") if a in agents)
        clf, fx = agents[top]
        Xd = fx(*feats["DEV"])[masks["DEV"]]
        yd = np.asarray([kmap.get(c, len(classes_k)) for c in ys["DEV"][masks["DEV"]]])
        imp = permutation_importance(clf, Xd, yd, n_repeats=5, random_state=args.seed, scoring="accuracy")
        names = list(TEXT_FEATURES) + list(TIMING_FEATURES) + (list(prosody_names) if top != "timing_agent" else []) \
            + (list(wavlm_names) if top == "wavlm_agent" else [])
        pd.DataFrame({"feature": names, "importance_mean": imp.importances_mean,
                      "importance_std": imp.importances_std}).sort_values("importance_mean", ascending=False) \
            .to_csv(args.output_dir / "timing_agent_feature_importance.csv", index=False)

    # cost of every agent: fit time (all agent seeds), size, CPU inference time on DEV target utterances
    cost_rows = []
    for (aname, (clf, fx)), fit in zip(agents.items(), FIT_LOG[-len(agents):]):
        Xd = fx(*feats["DEV"])[masks["DEV"]]
        t0 = time.perf_counter()
        for _ in range(3):
            clf.predict_proba(Xd)
        ms = (time.perf_counter() - t0) / 3 / max(1, len(Xd)) * 1000
        cost_rows.append({"agent": aname, **fit, **model_size(clf), "dev_target_n": int(len(Xd)),
                          "predict_ms_per_utterance": ms})
    pd.DataFrame(cost_rows).to_csv(args.output_dir / "agent_costs.csv", index=False)
    print("\n=== Agent cost (fit = all agent seeds; predict = CPU, batch over DEV target utterances) ===")
    print(pd.DataFrame(cost_rows).round(4).to_string(index=False))

    # grouped (block) permutation importance: all columns of a feature group shuffled together across
    # target utterances; measured on the agent alone and on the fused system at the DEV-selected weight
    if args.group_importance:
        top = next(a for a in ("wavlm_agent", "prosody_agent", "timing_agent") if a in agents)
        clf, fx = agents[top]
        gnames = list(TEXT_FEATURES) + list(TIMING_FEATURES) + (list(prosody_names) if top != "timing_agent" else []) \
            + (list(wavlm_names) if top == "wavlm_agent" else [])
        groups: Dict[str, List[int]] = defaultdict(list)
        for j, nm in enumerate(gnames):
            groups[feature_group(nm)].append(j)
        acoustic = [j for k, v in groups.items() if k not in ("text", "timing") for j in v]
        composite = {"ALL acoustic": acoustic, "ALL non-lexical (timing + acoustic)": groups["timing"] + acoustic}
        bname = "ensemble" if "ensemble" in bases else "stage1"
        w = select_w(ys["DEV"], bases[bname]["DEV"], agent_lp[(bname, top, "DEV")], masks["DEV"], L, grid, args.objective)
        rng = np.random.default_rng(args.seed)
        gi_rows = []
        for s in EVAL_SPLITS:
            m, y_s, blp = masks[s], ys[s], bases[bname][s]
            X = fx(*feats[s])[m]
            yk = np.asarray([kmap.get(c, len(classes_k)) for c in y_s[m]])
            protect = np.isin(blp.argmax(1), classes_k)

            def evaluate(Xp):
                alp = np.zeros_like(blp)
                alp[m] = agent_full_logp(clf, Xp, classes_k, blp[m])
                if not args.no_protect_rare:
                    alp[~protect] = 0.0
                p = fused_pred(blp, alp, m, w)
                return (float(np.mean(clf.predict(Xp) == yk)), float(np.mean(p == y_s)),
                        float(np.mean(p[m] == y_s[m])), g.metrics(y_s, p, L)["macro_f1"])

            ref = evaluate(X)
            base_acc = float(np.mean(blp.argmax(1) == y_s))
            gain = ref[1] - base_acc
            for gname, cols in list(sorted(groups.items())) + list(composite.items()):
                if not cols:
                    continue
                reps = []
                for _ in range(args.importance_repeats):
                    perm = rng.permutation(len(X))
                    Xp = X.copy()
                    Xp[:, cols] = X[perm][:, cols]
                    reps.append(evaluate(Xp))
                reps = np.asarray(reps)
                drop = ref - reps.mean(0)
                gi_rows.append({"split": s, "base": bname, "agent": top, "w": w, "group": gname, "n_features": len(cols),
                                "agent_target_acc_drop": drop[0], "system_acc_drop": drop[1],
                                "system_acc_drop_std": float(reps[:, 1].std()), "system_target_acc_drop": drop[2],
                                "system_macro_f1_drop": drop[3], "agent_gain_over_base": gain,
                                "share_of_agent_gain": drop[1] / gain if gain > 0 else float("nan")})
        gdf = pd.DataFrame(gi_rows)
        gdf.to_csv(args.output_dir / "group_importance.csv", index=False)
        show = gdf.copy()
        for c in ("agent_target_acc_drop", "system_acc_drop", "system_acc_drop_std", "system_target_acc_drop",
                  "system_macro_f1_drop", "agent_gain_over_base", "share_of_agent_gain"):
            show[c] = (show[c] * 100).round(2)
        print(f"\n=== Grouped permutation importance ({top} on {bname}, w={w}; drops in pp, "
              f"{args.importance_repeats} repeats; share = system drop / agent gain, in %) ===")
        print(show[["split", "group", "n_features", "agent_target_acc_drop", "system_acc_drop", "system_acc_drop_std",
                    "system_target_acc_drop", "system_macro_f1_drop", "share_of_agent_gain"]].to_string(index=False))

    # ---- per-utterance examples for the paper (--dump-examples) ---------------------------------
    if args.dump_examples:
        bname = "ensemble" if "ensemble" in bases else "stage1"
        aname = "prosody_agent" if "prosody_agent" in agents else "timing_agent"
        ex_rows = []
        for split in ("LOMO_DEV", "TEST"):
            s = "DEV" if split == "LOMO_DEV" else "TEST"
            y, mask = ys[s], masks[s]
            p_ens = saved[f"{split}__{bname}"]
            p_fin = saved[f"{split}__{bname}+{aname}"]
            alp = agent_lp[(bname, aname, s)]
            T, M, P = feats[s][0], feats[s][1], feats[s][2]
            pcols = {n: j for j, n in enumerate(prosody_names or [])}
            loud = pcols.get("loudness_sma3_amean__spkz")
            loud_raw = pcols.get("loudness_sma3_amean")
            for k in np.flatnonzero(mask):
                e = splits[s][k]
                t0, t1 = att.times_of(e)
                r = {"split": split, "id": e.unique_id, "meeting": e.meeting_id, "speaker": att.speaker_of(e),
                     "start": t0, "end": t1, "text": att.text_of(e), "norm_text": att.norm_text(att.text_of(e)),
                     "gold": labels[y[k]], "ensemble": labels[p_ens[k]], "final": labels[p_fin[k]],
                     "agent_top": labels[int(np.argmax(alp[k]))] if np.any(alp[k] != 0) else "",
                     "fixed": bool(p_ens[k] != y[k] and p_fin[k] == y[k]),
                     "broken": bool(p_ens[k] == y[k] and p_fin[k] != y[k])}
                r.update({n: float(M[k, j]) for j, n in enumerate(TIMING_FEATURES)})
                r["loudness_spkz"] = float(P[k, loud]) if loud is not None else np.nan
                r["loudness_raw"] = float(P[k, loud_raw]) if loud_raw is not None else np.nan
                ex_rows.append(r)
        out = Path(args.dump_examples)
        pd.DataFrame(ex_rows).to_csv(out, index=False)
        print(f"Wrote {len(ex_rows)} target utterances ({bname} vs {bname}+{aname}) to {out}")

    cfg = {"protocol": "timing_agent_v2" + ("+context_v1" if args.context_agents else ""), "stream": source, "coverage": cover, "target": args.target,
           "n_target": {s: int(masks[s].sum()) for s in SPLITS_ALL}, "agent_classes": [labels[c] for c in classes_k],
           "args": {k: str(v) for k, v in vars(args).items()}}
    (args.output_dir / "timing_agent_config.json").write_text(json.dumps(cfg, indent=2))

    # ---- report --------------------------------------------------------------------------------
    pd.set_option("display.width", 220)
    sdf = pd.DataFrame(rows)
    for c in ("accuracy", "macro_f1", "target_accuracy"):
        sdf[c] = (sdf[c] * 100).round(2)
    print("\n=== Systems (target = %s; agent weight chosen on DEV by %s) ===" % (args.target, args.objective))
    print(sdf[["split", "system", "accuracy", "macro_f1", "target_accuracy"]].to_string(index=False))
    print("\n=== Contrasts (paired whole-meeting bootstrap) ===")
    for _, r in cdf.iterrows():
        print(f"  {r.split:8s} {r.base:8s} {r.contrast:31s} dAcc {100*r.delta_accuracy:+.2f} "
              f"[{100*r.delta_accuracy_ci_low:.2f}, {100*r.delta_accuracy_ci_high:.2f}]  "
              f"dMF1 {100*r.delta_macro_f1:+.2f} [{100*r.delta_macro_f1_ci_low:.2f}, {100*r.delta_macro_f1_ci_high:.2f}]  "
              f"net {r.net_corrections:+.0f}")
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
    p.add_argument("--members", default="", help="Comma-separated seed predictions.npz: adds the ensemble base.")
    p.add_argument("--target", choices=["short_or_ambiguous", "short", "ambiguous", "all"], default="short_or_ambiguous")
    p.add_argument("--short-words", type=int, default=3)
    p.add_argument("--min-text-count", type=int, default=5)
    p.add_argument("--ambiguity-share", type=float, default=0.8)
    p.add_argument("--top-texts", type=int, default=200, help="Text-identity vocabulary size (<= 250).")
    p.add_argument("--min-class-count", type=int, default=50, help="Agent classes: target labels with >= this many TRAIN examples.")
    p.add_argument("--max-iter", type=int, default=300)
    p.add_argument("--weight-grid", nargs="+", default=["0", "0.1", "0.2", "0.3", "0.5", "0.75", "1.0", "1.5"])
    p.add_argument("--objective", choices=["accuracy", "macro_f1", "acc_at_mf1"], default="accuracy",
                   help="acc_at_mf1: highest accuracy whose macro-F1 is >= the base's minus --mf1-budget (on DEV).")
    p.add_argument("--mf1-budget", type=float, default=0.0, help="Macro-F1 loss allowed by acc_at_mf1, in points.")
    p.add_argument("--no-protect-rare", action="store_true",
                   help="Also fuse when the base predicts a label outside the agent's classes (old behaviour).")
    p.add_argument("--wavlm-pca", type=int, default=32, help="PCA components of the WavLM embedding (fit on TRAIN).")
    p.add_argument("--no-wavlm", action="store_true", help="Ignore WavLM embeddings in --prosody-npz.")
    p.add_argument("--prosody-npz", default=None,
                   help="Per-utterance acoustic features from extract_prosody_features.py; adds prosody_agent "
                        "(text + timing + prosody) and the PRIMARY contrast prosody vs timing.")
    p.add_argument("--labelled-stream-only", action="store_true", help="Compute timing from labelled examples only.")
    p.add_argument("--context-agents", action="store_true",
                   help="Add ctx_turn / ctx_prosody / spk_style agents and the ctx_gold ceiling on top of the prosody agent.")
    p.add_argument("--style-texts", type=int, default=8, help="Frequent short TRAIN texts tracked by the speaker-style block.")
    p.add_argument("--no-importance", action="store_true")
    p.add_argument("--group-importance", action="store_true",
                   help="Grouped permutation importance (text, timing, loudness, pitch, spectral, ...) of the top agent.")
    p.add_argument("--importance-repeats", type=int, default=5)
    p.add_argument("--prosody-subsets", nargs="*", default=None,
                   help="Ablation agents: text + timing + these acoustic groups, e.g. loudness pitch loudness+pitch "
                        "(groups: loudness pitch spectral voice_quality formants rhythm).")
    p.add_argument("--dump-examples", default=None,
                   help="CSV path: per-utterance DEV/TEST target examples (text, gold, ensemble, final, timing, loudness).")
    p.add_argument("--save-logp", default=None,
                   help="NPZ path: base and agent (text/timing/prosody) log-probs on all DEV/TEST utterances, "
                        "target masks, labels and meetings, for revision_analysis.py.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--agent-seeds", nargs="+", type=int, default=None,
                   help="Train every agent with these seeds and average their probabilities (one agent per type).")
    p.add_argument("--bootstrap-samples", type=int, default=1000)
    p.add_argument("--bootstrap-seed", type=int, default=1729)
    return p


if __name__ == "__main__":
    main()
