#!/usr/bin/env python3
"""MRDA oracle-gap diagnostics: seed control, transition ceiling and future-context probe.

Run beside experiment_mrda_roberta_cascades.py (imported as ``base`` for the exact
MRDA loader, 50-class label order, fixed 51/11/11 split, Stage-1 inference and metrics).

Why this script exists
======================
Across the consensus experiments the any-agent oracle promised about +1,138 TEST
corrections, the consensus-2+ oracle about +860-872, and the learned arbiters realised
only +18 to +70.  This script tests three explanations for that gap without touching
the existing pipeline:

1. Seed control ("is the headroom capability-specific?")
   ``train-candidates`` fine-tunes plain 50-class DA classifiers that differ only in
   their random seed (no TM/DS/CF auxiliary tasks, no turn features, no DS attention).
   ``analyze`` computes for them exactly the statistics reported for TM/DS/CF:
   any-agent oracle, consensus-3 / consensus-2+ repairs vs damage, fixes vs breaks per
   agent, correction overlap and error correlation.  If plain seeds produce a similar
   oracle and the same repair:damage ratio at a similar accuracy, the oracle headroom
   reflects generic model disagreement rather than complementary capabilities.

2. Transition ceiling ("how much can a gate that sees only the label pair get?")
   For every consensus set, the Stage1-label -> consensus-label pair table gives
   (a) the in-sample Bayes ceiling of any gate whose only input is that pair (and pair x
   Stage-1 confidence bin), and (b) an honest DEV-fit -> TEST-evaluated pair rule with
   meeting-bootstrap intervals.  Compare (a) with the consensus oracle and with the
   realised +18..+70.

3. Future-context probe (DIAGNOSTIC ONLY - the deployed system must remain causal)
   ``train-candidates --future-size k`` trains the same plain classifier on input that
   additionally contains the k following utterances.  ``analyze`` reports (i) the
   accuracy / macro-F1 / per-class change versus the matched causal model and (ii) an
   "arbiter test": on the eligible consensus disagreements, does a model that sees the
   future separate repairs from damage better than the same model without it?  A large
   gain means part of the gap is information that a causal system cannot have; a small
   gain means the missing information is elsewhere (prosody, annotation ambiguity).
   No future-context model is ever used as a deployable system in any output table.

Deployable by-product: ``analyze`` also reports a causal log-linear ensemble of Stage 1
with each causal candidate set (weight chosen on DEV), a cheap baseline that the agentic
system should beat.

Protocol notes
--------------
* Candidate models train on TRAIN only.  DEV selects the epoch (``--select-metric``)
  and, in ``analyze``, the ensemble weight and the pair rule.  TEST is evaluated once
  per frozen choice.  TEST has been inspected many times in this project, so treat TEST
  numbers here as exploratory; the DEV in-sample diagnostics are the primary evidence.
* Capability (TM/DS/CF) DEV/TEST predictions are read from the existing fully
  cross-fitted cache (scope ``full_train``) and aligned through the Stage-1 inference
  cache written by the same runs, so no upstream model is retrained.
* All bootstrap intervals resample whole meetings (paired) and are not
  multiplicity-adjusted.

Typical use (see run_mrda_oracle_gap.sh)
----------------------------------------
  # 1) seed control: three plain RoBERTa-base classifiers, history 25 (matches agents)
  python experiment_mrda_oracle_gap_diagnostics.py train-candidates \
      --data-path data/meetings_ICSI --output-dir results/mrda_oracle_gap \
      --condition plain_h25 --history-size 25 --future-size 0 --seeds 42 44 46

  # 2) future probe (diagnostic): same recipe + 1 and 3 following utterances
  python experiment_mrda_oracle_gap_diagnostics.py train-candidates ... \
      --condition future1_h25 --history-size 25 --future-size 1 --seeds 42

  # 3) CPU analysis
  python experiment_mrda_oracle_gap_diagnostics.py analyze \
      --data-path data/meetings_ICSI --output-dir results/mrda_oracle_gap \
      --stage1-npz <run>/stage1_inference_cache/inference_<hash>.npz \
      --capability-cache-dir results/mrda_consensus_fully_crossfit_seed42/fully_crossfit_cache_v1 \
      --capability-seed 42 \
      --candidate-set plain=results/mrda_oracle_gap/candidates/plain_h25 \
      --future-reference results/mrda_oracle_gap/candidates/plain_h25 \
      --future-probe future1=results/mrda_oracle_gap/candidates/future1_h25

Dependencies: torch transformers numpy pandas scikit-learn tqdm (torch/transformers
are needed only for training and for Stage-1 inference when no cache is given).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import importlib
import os


def _base_module_name() -> str:
    """--base-module NAME (any script in this family) or $DA_BASE_MODULE; default: the MRDA loader.

    For AMI use --base-module experiment_ami_roberta_cascades (fixed SA/SB/SC split).
    """
    for i, a in enumerate(sys.argv):
        if a == "--base-module" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith("--base-module="):
            return a.split("=", 1)[1]
    return os.environ.get("DA_BASE_MODULE", "experiment_mrda_roberta_cascades")


BASE_MODULE = _base_module_name()
try:
    base = importlib.import_module(BASE_MODULE)
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        f"Cannot import {BASE_MODULE}. Place this script next to {BASE_MODULE}.py "
        "(or put that module on PYTHONPATH)."
    ) from exc

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

PROTOCOL = "mrda_oracle_gap_diagnostics_v1"  # unchanged so existing MRDA caches stay valid
SPLITS = ("DEV", "TEST")
CAPABILITY_AGENTS = ("TM", "DS", "CF")


# =============================================================================
# Small utilities
# =============================================================================

def prog(iterable, *, desc: str, disable: bool, total: Optional[int] = None):
    if tqdm is None or disable:
        return iterable
    return tqdm(iterable, desc=desc, total=total, dynamic_ncols=True)


def sha1_json(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float64)


def meeting_of(uid: str) -> str:
    return str(uid).split("::", 1)[0]


# =============================================================================
# Data (exact base loader + causal / future serialisation)
# =============================================================================

SPLIT_ALIASES = {"TRAIN": ("TRAIN", "train", "SA", "sa"),
                 "DEV": ("DEV", "dev", "VALID", "valid", "SB", "sb"),
                 "TEST": ("TEST", "test", "SC", "sc")}


def base_namespace(data_path: Path, history_size: int, no_progress: bool,
                   extra_argv: Sequence[str] = ()) -> argparse.Namespace:
    """Build a namespace with every field base.load_splits expects, from base's own parser.

    The MRDA parser calls the data option --data-path (alias --sessions-dir); the AMI parser
    uses --sessions-dir. Both spellings are tried, and both attributes are set afterwards.
    """
    parser = base.build_parser()
    common = ["--output-dir", tempfile.gettempdir(), "--stage1-checkpoint", "UNUSED",
              "--history-size", str(int(history_size))]
    ns = None
    errors = []
    for data_flag in ("--data-path", "--sessions-dir"):
        argv = common + [data_flag, str(data_path)] + list(extra_argv)
        try:
            ns, _unknown = parser.parse_known_args(argv)
            break
        except SystemExit as exc:  # argparse error: try the other spelling
            errors.append(f"{data_flag}: exit {exc.code}")
    if ns is None:
        raise RuntimeError(f"{BASE_MODULE}.build_parser() rejected the arguments ({errors}); "
                           "pass the missing required flags with --base-args.")
    for attr in ("data_path", "sessions_dir"):
        setattr(ns, attr, Path(data_path))
    ns.history_size = int(history_size)
    ns.no_progress = bool(no_progress)
    return ns


def resolve_labels(ns: argparse.Namespace) -> List[str]:
    requested = [str(x).strip() for x in getattr(ns, "classes", None) or base.DEFAULT_LABEL_ORDER if str(x).strip()]
    dropped = {str(x).strip() for x in (getattr(ns, "drop_classes", None) or []) if str(x).strip()}
    labels = [x for x in requested if x not in dropped]
    if len(labels) != len(set(labels)) or not labels:
        raise ValueError("Invalid label list.")
    return labels


MEETING_ATTRS = ("meeting_id", "session_id", "dialogue_id", "conversation_id", "meeting", "session")
RECORD_ATTRS = ("record_id", "utterance_id", "segment_id", "da_id", "id")


class ExampleView:
    """Uniform view over a base-module Example (MRDA or AMI).

    Provides unique_id / meeting_id / record_id even when the base Example does not define
    them (the AMI Example has no unique_id); every other attribute is read from the
    original object, which is what the base module's own functions receive (``.raw``).
    """

    def __init__(self, raw: Any, unique_id: str, meeting_id: str, record_id: str):
        self.raw, self.unique_id, self.meeting_id, self.record_id = raw, unique_id, meeting_id, record_id

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "raw"), name)


def _first_attr(obj: Any, names: Sequence[str]) -> Optional[str]:
    for n in names:
        value = getattr(obj, n, None)
        if value is not None and not callable(value) and str(value) != "":
            return str(value)
    return None


def wrap_examples(split: str, rows: Sequence[Any]) -> List[ExampleView]:
    if not rows:
        return []
    first = rows[0]
    native_uid = isinstance(getattr(type(first), "unique_id", None), property) or hasattr(first, "unique_id")
    out: List[ExampleView] = []
    position: Counter = Counter()
    seen = set()
    for e in rows:
        meeting = _first_attr(e, MEETING_ATTRS)
        if meeting is None:
            fields = [a for a in dir(e) if not a.startswith("_")]
            raise AttributeError(f"{split}: cannot find a meeting/session field on {type(e).__name__}; fields: {fields}")
        record = _first_attr(e, RECORD_ATTRS)
        pos = position[meeting]
        position[meeting] += 1
        if record is None:
            record = f"pos{pos}"
        uid = str(e.unique_id) if native_uid else f"{meeting}::{record}"
        if uid in seen:  # duplicate record ids inside a meeting: disambiguate deterministically
            uid = f"{meeting}::{record}::pos{pos}"
        seen.add(uid)
        out.append(ExampleView(e, uid, meeting, record))
    if not native_uid:
        print(f"NOTE: {split} examples ({type(first).__name__}) have no unique_id; using '<meeting>::<record>' IDs.")
    return out


def canonical_splits(splits: Mapping[str, List[Any]]) -> Dict[str, List[Any]]:
    """Map the base module's split names (TRAIN/DEV/TEST or AMI SA/SB/SC) to TRAIN/DEV/TEST."""
    out = {}
    for canon, aliases in SPLIT_ALIASES.items():
        hit = [k for k in aliases if k in splits]
        if not hit:
            raise KeyError(f"{BASE_MODULE}.load_splits returned {list(splits)}; no {canon} split among {aliases}.")
        out[canon] = wrap_examples(canon, list(splits[hit[0]]))
    return out


def load_examples(data_path: Path, history_size: int, no_progress: bool,
                  base_argv: Sequence[str] = ()) -> Tuple[Dict[str, List[Any]], List[str], argparse.Namespace]:
    ns = base_namespace(data_path, history_size, no_progress, base_argv)
    splits = canonical_splits(base.load_splits(ns))
    labels = resolve_labels(ns)
    lab = set(labels)
    for split, rows in splits.items():
        bad = {e.label for e in rows if e.label not in lab}
        if bad:
            raise ValueError(f"{split} contains labels outside the label order: {sorted(bad)}")
        ids = [e.unique_id for e in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{split}: duplicate unique IDs.")
        if len({e.meeting_id for e in rows}) < 2:
            raise ValueError(f"{split}: fewer than two meetings; meeting-level analyses need more.")
    print(f"Data via {BASE_MODULE}: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()) + f"; {len(labels)} labels")
    return splits, labels, ns


def meeting_utterance_sequences(ns: argparse.Namespace) -> Dict[str, Tuple[List[Tuple[str, str, str]], Dict[str, int]]]:
    """Every text-bearing record per meeting in base's sort order.

    Mirrors base.build_meeting_examples: records sorted by (start, end, id); the record ID
    falls back to f"{meeting}_{idx}" with idx the position in the *sorted full* record list;
    every utterance with text contributes context, labelled or not.
    """
    data_path = Path(ns.data_path)
    files = [data_path] if data_path.is_file() else sorted(data_path.glob("*.json"))
    by_meeting: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for path in files:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        for record in base.extract_records(obj, path):
            mid = base.safe_str(record.get(ns.meeting_field))
            if mid:
                by_meeting[mid].append(record)
    out = {}
    for mid, records in by_meeting.items():
        records = sorted(records, key=lambda r: (
            base.safe_float(r.get(ns.start_field), 0.0),
            base.safe_float(r.get(ns.end_field), 0.0),
            base.safe_str(r.get(ns.id_field), "")))
        seq: List[Tuple[str, str, str]] = []
        pos: Dict[str, int] = {}
        for idx, r in enumerate(records):
            text = base.safe_str(r.get(ns.text_field))
            if not text:
                continue
            rid = base.safe_str(r.get(ns.id_field), f"{mid}_{idx}")
            speaker = base.safe_str(r.get(ns.speaker_field), "UNK") or "UNK"
            if rid in pos:
                raise ValueError(f"Duplicate record id {rid!r} in meeting {mid}; cannot place future context.")
            pos[rid] = len(seq)
            seq.append((rid, speaker, text))
        out[mid] = (seq, pos)
    return out


def future_suffix(ex: Any, k: int, sequences) -> str:
    if k <= 0:
        return ""
    seq, pos = sequences[ex.meeting_id]
    if ex.record_id not in pos:
        raise KeyError(f"Cannot locate {ex.unique_id} in the raw meeting sequence.")
    i = pos[ex.record_id]
    lines = [f"[+{j}] {spk or 'UNK'} : {txt}" for j, (_rid, spk, txt) in enumerate(seq[i + 1:i + 1 + k], start=1)]
    return ("\n" + "\n".join(lines)) if lines else ""


def build_texts(examples: Sequence[Any], future_size: int, sequences) -> List[str]:
    """Base causal serialisation (history + current) plus, optionally, k following lines."""
    if future_size <= 0:
        return [e.input_text for e in examples]
    return [e.input_text + future_suffix(e, future_size, sequences) for e in examples]


# =============================================================================
# Metrics and paired meeting bootstrap
# =============================================================================

def confusion(y: np.ndarray, pred: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(np.asarray(y, np.int64) * n + np.asarray(pred, np.int64), minlength=n * n).reshape(n, n).astype(np.float64)


def macro_f1_from_confusions(cm: np.ndarray) -> np.ndarray:
    """sklearn f1_score(labels=all, average='macro', zero_division=0) for a batch [B,L,L]."""
    cm = np.asarray(cm, dtype=np.float64)
    if cm.ndim == 2:
        cm = cm[None]
    tp = np.diagonal(cm, axis1=1, axis2=2)
    true = cm.sum(axis=2)
    predicted = cm.sum(axis=1)
    denom = true + predicted
    f1 = np.where(denom > 0, 2.0 * tp / np.where(denom > 0, denom, 1.0), 0.0)
    return f1.mean(axis=1)


def per_class_f1(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm)
    denom = cm.sum(axis=1) + cm.sum(axis=0)
    return np.where(denom > 0, 2.0 * tp / np.where(denom > 0, denom, 1.0), 0.0)


def metrics(y: np.ndarray, pred: np.ndarray, n: int) -> Dict[str, float]:
    cm = confusion(y, pred, n)
    support = cm.sum(axis=1)
    f1 = per_class_f1(cm)
    return {"accuracy": float(np.trace(cm) / max(1.0, cm.sum())),
            "macro_f1": float(f1.mean()),
            "weighted_f1": float((f1 * support).sum() / max(1.0, support.sum()))}


def intervention(y: np.ndarray, s1: np.ndarray, final: np.ndarray) -> Dict[str, int]:
    changed = final != s1
    s1c, fc = s1 == y, final == y
    wr = int(np.sum(changed & ~s1c & fc))
    rw = int(np.sum(changed & s1c & ~fc))
    return {"routed": int(changed.sum()), "repairs": wr, "damage": rw,
            "both_wrong_changed": int(np.sum(changed & ~s1c & ~fc)), "net_corrections": wr - rw}


def paired_meeting_bootstrap(y, pred_a, pred_b, meetings, n_labels, samples, seed, level=0.95) -> Dict[str, float]:
    """Paired whole-meeting bootstrap of (b - a) for accuracy, macro-F1 and net corrections."""
    y = np.asarray(y, np.int64)
    meetings = np.asarray(meetings)
    uniq = sorted(set(meetings.tolist()))
    m_index = {m: i for i, m in enumerate(uniq)}
    mi = np.asarray([m_index[m] for m in meetings])
    M, L = len(uniq), n_labels
    ca = np.zeros((M, L * L))
    cb = np.zeros((M, L * L))
    np.add.at(ca, (mi, y * L + np.asarray(pred_a, np.int64)), 1.0)
    np.add.at(cb, (mi, y * L + np.asarray(pred_b, np.int64)), 1.0)
    net_m = np.bincount(mi, weights=((pred_b == y).astype(float) - (pred_a == y).astype(float)), minlength=M)
    n_m = np.bincount(mi, minlength=M).astype(float)
    point = {
        "delta_accuracy": float(np.mean(pred_b == y) - np.mean(pred_a == y)),
        "delta_macro_f1": float(macro_f1_from_confusions(cb.sum(0).reshape(L, L))[0]
                                - macro_f1_from_confusions(ca.sum(0).reshape(L, L))[0]),
        "net_corrections": float(net_m.sum()),
    }
    if samples <= 0 or M < 2:
        return point
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, M, size=(samples, M))
    w = np.zeros((samples, M))
    np.add.at(w, (np.repeat(np.arange(samples), M), draws.ravel()), 1.0)
    fa = macro_f1_from_confusions((w @ ca).reshape(samples, L, L))
    fb = macro_f1_from_confusions((w @ cb).reshape(samples, L, L))
    ca_acc = (w @ ca[:, ::L + 1]).sum(1)  # diagonal entries are at multiples of L+1
    cb_acc = (w @ cb[:, ::L + 1]).sum(1)
    n = w @ n_m
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    for name, values in (("delta_macro_f1", fb - fa), ("delta_accuracy", (cb_acc - ca_acc) / n),
                         ("net_corrections", w @ net_m)):
        point[f"{name}_ci_low"] = float(np.percentile(values, lo))
        point[f"{name}_ci_high"] = float(np.percentile(values, hi))
    return point


def error_overlap(y, pred_a, pred_b) -> Dict[str, float]:
    """Agreement and error Jaccard of two single models (diversity, independent of Stage 1)."""
    ea, eb = pred_a != y, pred_b != y
    union = int(np.sum(ea | eb))
    return {"agreement": float(np.mean(pred_a == pred_b)),
            "error_jaccard": float(np.sum(ea & eb) / union) if union else float("nan")}


def paired_group_bootstrap(y, pairs, meetings, n_labels, samples, seed, level=0.95) -> Dict[str, float]:
    """Seed-averaged paired effect: mean over pairs of (treatment - control), with ONE whole-meeting
    bootstrap shared by all pairs (same resampled meetings for every seed), so the CI reflects meeting
    sampling of the averaged effect. pairs = [(pred_treatment, pred_control), ...]."""
    y = np.asarray(y, np.int64)
    meetings = np.asarray(meetings)
    uniq = sorted(set(meetings.tolist()))
    mi = np.asarray([{m: i for i, m in enumerate(uniq)}[m] for m in meetings])
    M, L, K = len(uniq), n_labels, len(pairs)
    n_m = np.bincount(mi, minlength=M).astype(float)
    point_acc, point_f1, per_pair = [], [], []
    conf = []
    for pt, pc in pairs:
        ct = np.zeros((M, L * L)); cc = np.zeros((M, L * L))
        np.add.at(ct, (mi, y * L + np.asarray(pt, np.int64)), 1.0)
        np.add.at(cc, (mi, y * L + np.asarray(pc, np.int64)), 1.0)
        conf.append((ct, cc))
        da = float(np.mean(pt == y) - np.mean(pc == y))
        df = float(macro_f1_from_confusions(ct.sum(0).reshape(L, L))[0] - macro_f1_from_confusions(cc.sum(0).reshape(L, L))[0])
        point_acc.append(da); point_f1.append(df)
        per_pair.append(error_overlap(y, pt, pc))
    out = {"n_pairs": K,
           "mean_delta_accuracy": float(np.mean(point_acc)), "mean_delta_macro_f1": float(np.mean(point_f1)),
           "pairs_positive_accuracy": int(sum(d > 0 for d in point_acc)),
           "pairs_positive_macro_f1": int(sum(d > 0 for d in point_f1)),
           "per_pair_delta_accuracy": " ".join(f"{d*100:+.2f}" for d in point_acc),
           "per_pair_delta_macro_f1": " ".join(f"{d*100:+.2f}" for d in point_f1),
           "mean_pair_agreement": float(np.mean([r["agreement"] for r in per_pair])),
           "mean_pair_error_jaccard": float(np.nanmean([r["error_jaccard"] for r in per_pair]))}
    if samples <= 0 or M < 2:
        return out
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, M, size=(samples, M))
    w = np.zeros((samples, M))
    np.add.at(w, (np.repeat(np.arange(samples), M), draws.ravel()), 1.0)
    n = w @ n_m
    acc_d = np.zeros(samples); f1_d = np.zeros(samples)
    for ct, cc in conf:
        f1_d += macro_f1_from_confusions((w @ ct).reshape(samples, L, L)) - macro_f1_from_confusions((w @ cc).reshape(samples, L, L))
        acc_d += ((w @ ct[:, ::L + 1]).sum(1) - (w @ cc[:, ::L + 1]).sum(1)) / n
    acc_d /= K; f1_d /= K
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    for name, v in (("mean_delta_accuracy", acc_d), ("mean_delta_macro_f1", f1_d)):
        out[f"{name}_ci_low"] = float(np.percentile(v, lo))
        out[f"{name}_ci_high"] = float(np.percentile(v, hi))
    return out


# =============================================================================
# Training plain candidates (seed control / future probe)
# =============================================================================

def train_candidates(args: argparse.Namespace) -> None:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    splits, labels, ns = load_examples(args.data_path, args.history_size, args.no_progress, args.base_argv)
    label2id = {x: i for i, x in enumerate(labels)}
    sequences = meeting_utterance_sequences(ns) if args.future_size > 0 else None
    texts = {s: build_texts(splits[s], args.future_size, sequences) for s in ("TRAIN", "DEV", "TEST")}
    ys = {s: np.asarray([label2id[e.label] for e in splits[s]], dtype=np.int64) for s in ("TRAIN", "DEV", "TEST")}
    ids = {s: [e.unique_id for e in splits[s]] for s in ("TRAIN", "DEV", "TEST")}
    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        raise RuntimeError("--device cuda requested but CUDA is unavailable.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tokenizer.truncation_side = "left"  # keep current utterance (+ future lines); drop oldest history
    print(f"Tokenising (history={args.history_size}, future={args.future_size}, max_length={args.max_length})")
    encoded = {s: tokenizer(texts[s], truncation=True, max_length=args.max_length)["input_ids"] for s in texts}

    # Truncation audit: is the current utterance (and its future lines) fully preserved?
    audit = {}
    for s in ("TRAIN", "DEV", "TEST"):
        suffix = [('"current"' + t.split('"current"', 1)[1]) if '"current"' in t else t for t in texts[s]]
        lens = np.asarray([len(x) for x in tokenizer(suffix, add_special_tokens=False)["input_ids"]])
        full = np.asarray([len(x) for x in tokenizer(texts[s], add_special_tokens=False)["input_ids"]])
        audit[s] = {"n": len(texts[s]),
                    "current_plus_future_truncated": int(np.sum(lens > args.max_length - 2)),
                    "any_history_truncated": int(np.sum(full > args.max_length - 2)),
                    "mean_tokens": float(full.mean())}
    print("Truncation audit:", json.dumps(audit))

    data_meta = {s: sha1_json(list(zip(ids[s], texts[s]))) for s in texts}
    recipe = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
              if k in ("model_name", "history_size", "future_size", "max_length", "epochs", "learning_rate",
                       "weight_decay", "warmup_ratio", "batch_size", "grad_accum", "select_metric", "amp",
                       "gradient_clip")}

    class Enc(Dataset):
        def __init__(self, input_ids, y):
            self.x, self.y = input_ids, y

        def __len__(self):
            return len(self.x)

        def __getitem__(self, i):
            return self.x[i], int(self.y[i])

    pad_id = tokenizer.pad_token_id

    def collate(rows):
        width = max(len(r[0]) for r in rows)
        ids_t = torch.full((len(rows), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, (x, _y) in enumerate(rows):
            ids_t[i, :len(x)] = torch.tensor(x, dtype=torch.long)
            mask[i, :len(x)] = 1
        return ids_t, mask, torch.tensor([r[1] for r in rows], dtype=torch.long)

    use_amp = bool(args.amp and device.type == "cuda")
    if use_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        amp_dtype = torch.bfloat16  # unused (autocast disabled); bf16 avoids CPU-autocast dtype warnings

    @torch.no_grad()
    def predict(model, split):
        model.eval()
        loader = DataLoader(Enc(encoded[split], ys[split]), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate)
        out = []
        for ids_t, mask, _y in prog(loader, desc=f"Predict {split}", disable=args.no_progress, total=len(loader)):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(input_ids=ids_t.to(device), attention_mask=mask.to(device)).logits
            out.append(logits.float().cpu().numpy())
        return np.concatenate(out, axis=0)

    for seed in args.seeds:
        run_dir = args.output_dir / "candidates" / args.condition / f"seed_{seed}"
        meta = {"protocol": PROTOCOL, "condition": args.condition, "seed": int(seed), "recipe": recipe,
                "labels": labels, "data": data_meta}
        marker, pred_file = run_dir / "complete.json", run_dir / "predictions.npz"
        if marker.exists() and pred_file.exists():
            saved = json.loads(marker.read_text())
            if saved.get("metadata") == meta:
                print(f"[{args.condition} seed {seed}] complete; reusing.")
                continue
            if not args.overwrite:
                raise ValueError(f"{run_dir} holds a different recipe; use a new --condition or --overwrite.")
        run_dir.mkdir(parents=True, exist_ok=True)

        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=label2id,
            ignore_mismatched_sizes=True).to(device)
        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable()
        g = torch.Generator(); g.manual_seed(int(seed))
        train_loader = DataLoader(Enc(encoded["TRAIN"], ys["TRAIN"]), batch_size=args.batch_size, shuffle=True,
                                  collate_fn=collate, generator=g)
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        groups = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
                   "weight_decay": args.weight_decay},
                  {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
                   "weight_decay": 0.0}]
        optimizer = torch.optim.AdamW(groups, lr=args.learning_rate)
        steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * steps), steps)
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
        except (AttributeError, TypeError):  # older torch
            scaler = torch.cuda.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)
        loss_fn = nn.CrossEntropyLoss()

        history, best = [], None
        t0 = time.time()
        for epoch in range(1, args.epochs + 1):
            model.train()
            total, rows = 0.0, 0
            optimizer.zero_grad(set_to_none=True)
            iterator = prog(train_loader, desc=f"{args.condition} s{seed} ep{epoch}", disable=args.no_progress,
                            total=len(train_loader))
            for step, (ids_t, mask, yb) in enumerate(iterator, start=1):
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(input_ids=ids_t.to(device), attention_mask=mask.to(device)).logits
                loss = loss_fn(logits.float(), yb.to(device))
                scaler.scale(loss / args.grad_accum).backward()
                total += float(loss.detach()) * len(yb)
                rows += len(yb)
                if step % args.grad_accum == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            dev_logits = predict(model, "DEV")
            dev_m = metrics(ys["DEV"], dev_logits.argmax(1), len(labels))
            row = {"epoch": epoch, "train_loss": total / max(1, rows), **{f"DEV_{k}": v for k, v in dev_m.items()},
                   "minutes": (time.time() - t0) / 60}
            history.append(row)
            print(json.dumps(row))
            score = dev_m[args.select_metric] if args.select_metric != "last" else epoch
            if best is None or score > best["score"] + 1e-12:
                test_logits = predict(model, "TEST")  # computed only for the new best epoch; TEST never selects
                best = {"score": score, "epoch": epoch, "dev_logits": dev_logits, "test_logits": test_logits}
                if args.save_model:
                    model.save_pretrained(run_dir / "best_model")
                    tokenizer.save_pretrained(run_dir / "best_model")
        np.savez_compressed(pred_file,
                            dev_ids=np.asarray(ids["DEV"]), dev_logits=best["dev_logits"].astype(np.float32),
                            test_ids=np.asarray(ids["TEST"]), test_logits=best["test_logits"].astype(np.float32),
                            labels=np.asarray(labels))
        pd.DataFrame(history).to_csv(run_dir / "epoch_history.csv", index=False)
        write_json(marker, {"metadata": meta, "best_epoch": best["epoch"], "select_metric": args.select_metric,
                            "truncation_audit": audit, "history": history})
        print(f"[{args.condition} seed {seed}] best epoch {best['epoch']} -> {pred_file}")
        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================================
# Loading predictions for analysis
# =============================================================================

@dataclass
class SplitData:
    ids: List[str]
    y: np.ndarray
    meetings: np.ndarray


def _find_key(data, split: str, field: str) -> Optional[str]:
    for key in (f"{split.lower()}_{field}", f"{split.upper()}_{field}", f"{split}_{field}"):
        if key in data.files:
            return key
    return None


def load_split_npz(path: Path) -> Dict[str, Tuple[List[str], np.ndarray]]:
    """Read {dev,test}_{ids,logits} (Stage-1 inference cache and this script's format)."""
    out = {}
    with np.load(path, allow_pickle=False) as data:
        for split in SPLITS:
            ki, kl = _find_key(data, split, "ids"), _find_key(data, split, "logits")
            if ki is None or kl is None:
                raise KeyError(f"{path} lacks {split.lower()}_ids/{split.lower()}_logits (keys: {data.files}).")
            out[split] = ([str(x) for x in data[ki].tolist()], np.asarray(data[kl], dtype=np.float64))
    return out


def align(ids_src: Sequence[str], arr: np.ndarray, ids_dst: Sequence[str], what: str) -> np.ndarray:
    index = {u: i for i, u in enumerate(ids_src)}
    if len(index) != len(ids_src):
        raise ValueError(f"{what}: duplicate IDs.")
    missing = [u for u in ids_dst if u not in index]
    if missing:
        raise ValueError(f"{what}: {len(missing)} of {len(ids_dst)} IDs missing (e.g. {missing[:3]}).")
    return arr[[index[u] for u in ids_dst]]


def resolve_npz(path: Optional[Path], pattern: str = "inference_*.npz") -> Optional[Path]:
    """Accept a file or a directory holding exactly one matching NPZ (e.g. stage1_inference_cache/)."""
    if path is None or path.is_file():
        return path
    if path.is_dir():
        found = sorted(path.rglob(pattern))
        if len(found) == 1:
            return found[0]
        raise ValueError(f"{path} contains {len(found)} files matching {pattern}; pass the exact file.")
    raise FileNotFoundError(path)


def stage1_logits(args, split_data: Dict[str, SplitData], labels: List[str]) -> Dict[str, np.ndarray]:
    if args.stage1_npz is not None:
        loaded = load_split_npz(args.stage1_npz)
        return {s: align(loaded[s][0], loaded[s][1], split_data[s].ids, f"Stage1 {s}") for s in SPLITS}
    if args.stage1_checkpoint is None:
        raise ValueError("Give --stage1-npz (preferred) or --stage1-checkpoint.")
    cache = args.output_dir / "stage1_inference" / f"stage1_{sha1_json([str(args.stage1_checkpoint), args.stage1_history_size, args.stage1_max_length, labels])}.npz"
    if cache.exists():
        loaded = load_split_npz(cache)
        return {s: align(loaded[s][0], loaded[s][1], split_data[s].ids, f"Stage1 {s}") for s in SPLITS}
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    splits45, _labels, _ns = load_examples(args.data_path, args.stage1_history_size, args.no_progress, args.base_argv)
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    tok = AutoTokenizer.from_pretrained(args.stage1_checkpoint, use_fast=True)
    tok.truncation_side = "left"
    model = AutoModelForSequenceClassification.from_pretrained(args.stage1_checkpoint).to(device).eval()
    arrays, result = {}, {}
    for s in SPLITS:
        views = splits45[s]
        out = base.run_stage1(model, tok, [v.raw for v in views], labels, args.stage1_max_length,
                              args.batch_size_stage1, 0, device, args.no_progress, f"Stage1 {s}")
        logits = np.asarray(out.logits, np.float64)
        ids = [v.unique_id for v in views]  # rows follow the order of the examples passed in
        if len(logits) != len(ids):
            raise ValueError(f"Stage1 {s}: {len(logits)} logit rows for {len(ids)} examples.")
        y_out = getattr(out, "y_true", None)
        y_exp = np.asarray([labels.index(v.label) for v in views])
        if y_out is not None and not np.array_equal(np.asarray(y_out), y_exp):
            raise ValueError(f"Stage1 {s}: label order of run_stage1 output differs from the input examples.")
        arrays[f"{s.lower()}_ids"] = np.asarray(ids)
        arrays[f"{s.lower()}_logits"] = logits.astype(np.float32)
        result[s] = align(ids, logits, split_data[s].ids, f"Stage1 {s}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **arrays)
    return result


def load_candidate_dir(spec: str) -> Tuple[str, List[Tuple[str, Path]]]:
    """NAME=DIR (seed_*/predictions.npz inside) or NAME=file1.npz,file2.npz,..."""
    if "=" not in spec:
        raise ValueError(f"Expected NAME=PATH, got {spec!r}")
    name, raw = spec.split("=", 1)
    members: List[Tuple[str, Path]] = []
    parts = [x for x in raw.split(",") if x]
    for part in parts:
        p = Path(part)
        if p.is_dir():
            found = sorted(p.glob("seed_*/predictions.npz"))
            if not found and (p / "predictions.npz").exists():
                found = [p / "predictions.npz"]
            # several directories (e.g. one per capability agent): keep the condition name in the tag
            members += [((f"{name}/{p.name}/{f.parent.name}" if len(parts) > 1 else f"{name}/{f.parent.name}"), f)
                        for f in found]
        elif p.is_file():
            members.append((f"{name}/{p.parent.parent.name}/{p.parent.name}", p))
        else:
            raise FileNotFoundError(p)
    if not members:
        raise FileNotFoundError(f"No predictions.npz under {raw}")
    return name, members


def find_capability_predictions(cache_dir: Path, seed: int, scope: str) -> Path:
    hits = []
    for marker in cache_dir.rglob("complete.json"):
        try:
            meta = json.loads(marker.read_text()).get("metadata", {})
        except (json.JSONDecodeError, OSError):
            continue
        if meta.get("scope") == scope and int(meta.get("seed", -1)) == int(seed) and (marker.parent / "predictions.npz").exists():
            hits.append(marker.parent / "predictions.npz")
    if not hits:
        raise FileNotFoundError(f"No candidate cache with scope={scope!r}, seed={seed} under {cache_dir}. "
                                "Pass --capability-predictions-npz explicitly.")
    if len(hits) > 1:
        print(f"NOTE: {len(hits)} matching capability caches; using the newest: " + ", ".join(map(str, hits)))
        hits.sort(key=lambda p: p.stat().st_mtime)
    return hits[-1]


def load_capability(args, split_data) -> Dict[str, Dict[str, np.ndarray]]:
    """TM/DS/CF DEV/TEST logits from the fully cross-fitted cache, aligned via Stage-1 cache IDs."""
    path = args.capability_predictions_npz or find_capability_predictions(args.capability_cache_dir, args.capability_seed,
                                                                          args.capability_scope)
    id_source = args.capability_ids_npz or args.stage1_npz
    if id_source is None:
        raise ValueError("Capability predictions store no IDs: give --capability-ids-npz (the Stage-1 inference cache "
                         "written by the same run) or --stage1-npz.")
    with np.load(id_source, allow_pickle=False) as d:
        bundle_ids = {s: [str(x) for x in d[_find_key(d, s, "ids")].tolist()] for s in SPLITS}
    out: Dict[str, Dict[str, np.ndarray]] = {a: {} for a in CAPABILITY_AGENTS}
    with np.load(path, allow_pickle=False) as data:
        for s in SPLITS:
            for a in CAPABILITY_AGENTS:
                key = f"{s}::{a}::logits"
                if key not in data.files:
                    raise KeyError(f"{path} lacks {key}; keys: {data.files[:10]}...")
                logits = np.asarray(data[key], np.float64)
                if len(logits) != len(bundle_ids[s]):
                    raise ValueError(f"{key}: {len(logits)} rows but {len(bundle_ids[s])} IDs in {id_source}. "
                                     "Use the Stage-1 cache written by the same run as the capability cache.")
                out[a][s] = align(bundle_ids[s], logits, split_data[s].ids, f"capability {a} {s}")
    print(f"Loaded capability candidates from {path}")
    return out


# =============================================================================
# Analyses
# =============================================================================

def consensus(preds: np.ndarray, probs: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Majority label and its vote count; ties broken by summed member probability."""
    n, m = preds.shape
    counts = (preds[:, :, None] == preds[:, None, :]).sum(axis=2)  # [N,M] votes for member j's label
    prob_sum = np.zeros((n, m))
    for p in probs:
        prob_sum += p[np.arange(n)[:, None], preds]
    score = counts * 1e6 + prob_sum
    j = score.argmax(axis=1)
    return preds[np.arange(n), j], counts[np.arange(n), j]


def oracle_rows(set_name, members, s1_pred, member_probs, y, meetings, n_labels, split) -> Tuple[Dict, List[Dict], Dict]:
    preds = np.stack([p.argmax(1) for p in member_probs], axis=1)
    m = preds.shape[1]
    s1_wrong = s1_pred != y
    correct = preds == y[:, None]
    fixers = (correct & s1_wrong[:, None]).sum(axis=1)
    recoverable = s1_wrong & (fixers > 0)
    oracle_pred = np.where(recoverable, y, s1_pred)
    s1m, om = metrics(y, s1_pred, n_labels), metrics(y, oracle_pred, n_labels)

    member_rows = []
    for j, name in enumerate(members):
        pj = preds[:, j]
        mm = metrics(y, pj, n_labels)
        fixes = int(np.sum(s1_wrong & (pj == y)))
        breaks = int(np.sum(~s1_wrong & (pj != y)))
        member_rows.append({"split": split, "set": set_name, "member": name, **mm,
                            "disagree_with_stage1": float(np.mean(pj != s1_pred)),
                            "fixes_stage1_errors": fixes, "breaks_stage1_correct": breaks,
                            "breaks_per_fix": breaks / max(1, fixes),
                            "error_jaccard_with_stage1": float(np.sum((pj != y) & s1_wrong) / max(1, np.sum((pj != y) | s1_wrong)))})
    pair_agree, pair_err = [], []
    for a in range(m):
        for b in range(a + 1, m):
            pair_agree.append(np.mean(preds[:, a] == preds[:, b]))
            wa, wb = preds[:, a] != y, preds[:, b] != y
            pair_err.append(np.sum(wa & wb) / max(1, np.sum(wa | wb)))

    row = {"split": split, "set": set_name, "n_members": m, "n": len(y),
           "stage1_accuracy": s1m["accuracy"], "stage1_macro_f1": s1m["macro_f1"],
           "stage1_errors": int(s1_wrong.sum()),
           "mean_member_accuracy": float(np.mean([r["accuracy"] for r in member_rows])),
           "mean_member_breaks_per_fix": float(np.mean([r["breaks_per_fix"] for r in member_rows])),
           "mean_pairwise_agreement": float(np.mean(pair_agree)) if pair_agree else float("nan"),
           "mean_pairwise_error_jaccard": float(np.mean(pair_err)) if pair_err else float("nan"),
           "any_oracle_repairs": int(recoverable.sum()),
           "any_oracle_recoverable_rate": float(recoverable.sum() / max(1, s1_wrong.sum())),
           "any_oracle_accuracy": om["accuracy"], "any_oracle_macro_f1": om["macro_f1"]}
    for k in range(m + 1):
        row[f"errors_fixed_by_exactly_{k}"] = int(np.sum(s1_wrong & (fixers == k)))

    label, votes = consensus(preds, member_probs)
    info = {"consensus_label": label, "votes": votes}
    for tag, mask in (("unanimous", votes == m), ("consensus2plus", votes >= 2)):
        elig = mask & (label != s1_pred)
        rep = int(np.sum(elig & (label == y)))
        dmg = int(np.sum(elig & (s1_pred == y)))
        bw = int(np.sum(elig)) - rep - dmg
        cons_oracle = np.where(elig & (label == y), y, s1_pred)
        cm_ = metrics(y, cons_oracle, n_labels)
        row.update({f"{tag}_eligible": int(elig.sum()), f"{tag}_repairs": rep, f"{tag}_damage": dmg,
                    f"{tag}_both_wrong": bw, f"{tag}_raw_override_net": rep - dmg,
                    f"{tag}_repair_rate": rep / max(1, int(elig.sum())),
                    f"{tag}_damage_per_repair": dmg / max(1, rep),
                    f"{tag}_oracle_accuracy": cm_["accuracy"], f"{tag}_oracle_macro_f1": cm_["macro_f1"]})
        info[f"eligible_{tag}"] = elig
    return row, member_rows, info


def transition_analysis(set_name, labels, y, s1_prob, cons, elig, meetings, fit_on: Dict, args, split) -> Tuple[Dict, List[Dict]]:
    """Pair-only gate: Bayes ceiling in-sample, plus a frozen DEV-fit rule when fit_on is given."""
    n = len(labels)
    s1 = s1_prob.argmax(1)
    conf = s1_prob.max(1)
    rep = elig & (cons == y)
    dmg = elig & (s1 == y)
    pair = s1 * n + np.where(elig, cons, 0)
    R = np.bincount(pair[elig], weights=rep[elig].astype(float), minlength=n * n)
    D = np.bincount(pair[elig], weights=dmg[elig].astype(float), minlength=n * n)
    N = np.bincount(pair[elig], minlength=n * n).astype(float)
    row = {"split": split, "set": set_name, "eligible": int(elig.sum()), "consensus_oracle_repairs": int(rep.sum()),
           "raw_override_net": int(rep.sum() - dmg.sum()), "n_pairs_observed": int(np.sum(N > 0)),
           "pair_only_insample_ceiling_net": float(np.maximum(R - D, 0).sum()),
           "pair_only_insample_ceiling_repairs": float(R[(R - D) > 0].sum())}
    # pair x Stage-1 confidence tercile (bins from this split's eligible set)
    edges = np.quantile(conf[elig], [1 / 3, 2 / 3]) if elig.any() else np.array([0.5, 0.8])
    cb = np.digitize(conf, edges)
    key = pair * 3 + cb
    R3 = np.bincount(key[elig], weights=rep[elig].astype(float), minlength=n * n * 3)
    D3 = np.bincount(key[elig], weights=dmg[elig].astype(float), minlength=n * n * 3)
    row["pair_x_conf_insample_ceiling_net"] = float(np.maximum(R3 - D3, 0).sum())

    table = []
    order = np.argsort(-(R + D))
    for p in order[:args.transition_table_rows]:
        if N[p] == 0:
            break
        table.append({"split": split, "set": set_name, "stage1_label": labels[p // n], "consensus_label": labels[p % n],
                      "eligible": int(N[p]), "repairs": int(R[p]), "damage": int(D[p]),
                      "both_wrong": int(N[p] - R[p] - D[p]), "repair_rate": R[p] / N[p], "net_if_override": int(R[p] - D[p])})

    if fit_on is not None:
        Rf, Df, Nf = fit_on["R"], fit_on["D"], fit_on["N"]
        # Override a pair iff its fitted repair surplus is positive with enough support.
        allowed = (Nf >= args.transition_min_support) & ((Rf - Df) / np.maximum(Nf, 1) > args.transition_margin)
        route = elig & allowed[pair]
        final = np.where(route, cons, s1)
        iv = intervention(y, s1, final)
        bs = paired_meeting_bootstrap(y, s1, final, meetings, n, args.bootstrap_samples, args.bootstrap_seed)
        mm = metrics(y, final, n)
        row.update({"frozen_rule_fit_split": fit_on["split"], "frozen_rule_pairs": int(allowed.sum()),
                    "frozen_rule_routed": iv["routed"], "frozen_rule_repairs": iv["repairs"],
                    "frozen_rule_damage": iv["damage"], "frozen_rule_net": iv["net_corrections"],
                    "frozen_rule_accuracy": mm["accuracy"], "frozen_rule_macro_f1": mm["macro_f1"],
                    **{f"frozen_rule_{k}": v for k, v in bs.items()}})
    return row, table, {"R": R, "D": D, "N": N, "split": split}


def ensemble_rows(set_name, s1_prob, member_probs, ys, meetings, n_labels, args) -> List[Dict]:
    """Causal log-linear ensemble of Stage 1 and a candidate set; weight chosen on DEV."""
    def mix(split, w):
        logm = np.mean([np.log(np.clip(p, 1e-12, 1)) for p in member_probs[split]], axis=0)
        return ((1 - w) * np.log(np.clip(s1_prob[split], 1e-12, 1)) + w * logm).argmax(1)
    rows = []
    for metric in ("macro_f1", "accuracy"):
        scored = [(metrics(ys["DEV"], mix("DEV", w), n_labels)[metric], -w, w) for w in args.ensemble_weights]
        _score, _neg, w = max(scored)
        for split in SPLITS:
            s1 = s1_prob[split].argmax(1)
            pred = mix(split, w)
            mm = metrics(ys[split], pred, n_labels)
            bs = paired_meeting_bootstrap(ys[split], s1, pred, meetings[split], n_labels, args.bootstrap_samples,
                                          args.bootstrap_seed)
            rows.append({"split": split, "set": set_name, "selected_on_DEV_by": metric, "weight": w, **mm,
                         **intervention(ys[split], s1, pred), **bs})
    return rows


def arbiter_rows(probe_name, seed_tag, arb_past, arb_future, y, s1_pred, cons, elig, meetings, n_labels, set_name, split, args):
    """On eligible disagreements, override iff the arbiter prefers the consensus label over Stage 1's."""
    rows = []
    idx = np.arange(len(y))
    for tag, p in (("causal_arbiter", arb_past), ("future_arbiter", arb_future)):
        prefer = p[idx, np.where(elig, cons, 0)] > p[idx, s1_pred]
        route = elig & prefer
        final = np.where(route, cons, s1_pred)
        iv = intervention(y, s1_pred, final)
        rows.append({"split": split, "probe": probe_name, "seed": seed_tag, "consensus_set": set_name, "arbiter": tag,
                     "eligible": int(elig.sum()), **iv,
                     "repair_recall": iv["repairs"] / max(1, int(np.sum(elig & (cons == y)))),
                     "repair_precision": iv["repairs"] / max(1, iv["routed"]),
                     **metrics(y, final, n_labels)})
    past_final = np.where(elig & (arb_past[idx, np.where(elig, cons, 0)] > arb_past[idx, s1_pred]), cons, s1_pred)
    fut_final = np.where(elig & (arb_future[idx, np.where(elig, cons, 0)] > arb_future[idx, s1_pred]), cons, s1_pred)
    bs = paired_meeting_bootstrap(y, past_final, fut_final, meetings, n_labels, args.bootstrap_samples, args.bootstrap_seed)
    rows.append({"split": split, "probe": probe_name, "seed": seed_tag, "consensus_set": set_name,
                 "arbiter": "future_minus_causal", **{f"paired_{k}": v for k, v in bs.items()}})
    return rows


def analyze(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.stage1_npz = resolve_npz(args.stage1_npz)
    args.capability_ids_npz = resolve_npz(args.capability_ids_npz)
    splits, labels, _ns = load_examples(args.data_path, args.history_size, args.no_progress, args.base_argv)
    n_labels = len(labels)
    label2id = {x: i for i, x in enumerate(labels)}
    sd = {s: SplitData(ids=[e.unique_id for e in splits[s]],
                       y=np.asarray([label2id[e.label] for e in splits[s]], np.int64),
                       meetings=np.asarray([e.meeting_id for e in splits[s]])) for s in SPLITS}
    ys = {s: sd[s].y for s in SPLITS}
    meetings = {s: sd[s].meetings for s in SPLITS}

    s1_prob = {s: softmax_np(v) for s, v in stage1_logits(args, sd, labels).items()}
    s1_pred = {s: s1_prob[s].argmax(1) for s in SPLITS}
    for s in SPLITS:
        print(f"Stage1 {s}: " + json.dumps(metrics(ys[s], s1_pred[s], n_labels)))

    # ---- candidate sets ---------------------------------------------------
    sets: Dict[str, Tuple[List[str], Dict[str, List[np.ndarray]]]] = {}
    set_files: Dict[str, set] = defaultdict(set)
    if args.capability_cache_dir is not None or args.capability_predictions_npz is not None:
        cap = load_capability(args, sd)
        sets["capability_TM_DS_CF"] = (list(CAPABILITY_AGENTS),
                                       {s: [softmax_np(cap[a][s]) for a in CAPABILITY_AGENTS] for s in SPLITS})
    for spec in args.candidate_set:
        name, members = load_candidate_dir(spec)
        if args.max_members:
            members = members[:args.max_members]
        probs = {s: [] for s in SPLITS}
        for _tag, path in members:
            loaded = load_split_npz(path)
            for s in SPLITS:
                probs[s].append(softmax_np(align(loaded[s][0], loaded[s][1], sd[s].ids, str(path))))
        sets[name] = ([t for t, _ in members], probs)
        set_files[name] = {str(Path(pth).resolve()) for _t, pth in members}
    if not sets:
        raise ValueError("No candidate sets: give --capability-cache-dir and/or --candidate-set.")

    # ---- 1) oracle / consensus statistics --------------------------------
    oracle_table, member_table, infos = [], [], {}
    for name, (members, probs) in sets.items():
        for s in SPLITS:
            row, mrows, info = oracle_rows(name, members, s1_pred[s], probs[s], ys[s], meetings[s], n_labels, s)
            oracle_table.append(row)
            member_table += mrows
            infos[(name, s)] = info
    pd.DataFrame(oracle_table).to_csv(args.output_dir / "oracle_summary.csv", index=False)
    pd.DataFrame(member_table).to_csv(args.output_dir / "oracle_members.csv", index=False)

    # ---- 2) transition ceiling -------------------------------------------
    trans_rows, trans_tables = [], []
    for name in sets:
        fitted = None
        for s in ("DEV", "TEST"):
            info = infos[(name, s)]
            row, table, fit = transition_analysis(name, labels, ys[s], s1_prob[s], info["consensus_label"],
                                                  info["eligible_consensus2plus"], meetings[s],
                                                  fitted if s == "TEST" else None, args, s)
            trans_rows.append(row)
            trans_tables += table
            if s == "DEV":
                fitted = fit
    pd.DataFrame(trans_rows).to_csv(args.output_dir / "transition_ceiling.csv", index=False)
    pd.DataFrame(trans_tables).to_csv(args.output_dir / "transition_table.csv", index=False)

    # ---- 3) deployable causal ensemble baseline --------------------------
    ens = []
    for name, (_members, probs) in sets.items():
        ens += ensemble_rows(name, s1_prob, probs, ys, meetings, n_labels, args)
    pd.DataFrame(ens).to_csv(args.output_dir / "ensemble_baseline.csv", index=False)

    # ---- 4) future-context probe (diagnostic only) ------------------------
    if args.future_probe:
        if args.future_reference is None:
            raise ValueError("--future-probe needs --future-reference (the matched causal condition, future_size=0).")
        _ref_name, ref_members = load_candidate_dir(f"ref={args.future_reference}")
        ref = {Path(p).parent.name: load_split_npz(p) for _t, p in ref_members}
        probe_rows, class_rows, arb_rows = [], [], []
        for spec in args.future_probe:
            probe_name, fut_members = load_candidate_dir(spec)
            for _tag, path in fut_members:
                seed_tag = path.parent.name
                if seed_tag not in ref:
                    print(f"NOTE: {probe_name} {seed_tag} has no matched causal reference; skipped.")
                    continue
                fut = load_split_npz(path)
                for s in SPLITS:
                    pp = softmax_np(align(ref[seed_tag][s][0], ref[seed_tag][s][1], sd[s].ids, "reference"))
                    fp = softmax_np(align(fut[s][0], fut[s][1], sd[s].ids, str(path)))
                    pa, fa = pp.argmax(1), fp.argmax(1)
                    bs = paired_meeting_bootstrap(ys[s], pa, fa, meetings[s], n_labels, args.bootstrap_samples,
                                                  args.bootstrap_seed)
                    s1w = s1_pred[s] != ys[s]
                    probe_rows.append({"split": s, "probe": probe_name, "seed": seed_tag,
                                       **{f"causal_{k}": v for k, v in metrics(ys[s], pa, n_labels).items()},
                                       **{f"future_{k}": v for k, v in metrics(ys[s], fa, n_labels).items()},
                                       "stage1_errors_fixed_by_causal": int(np.sum(s1w & (pa == ys[s]))),
                                       "stage1_errors_fixed_by_future": int(np.sum(s1w & (fa == ys[s]))),
                                       **{f"paired_{k}": v for k, v in bs.items()}})
                    f_c = per_class_f1(confusion(ys[s], pa, n_labels))
                    f_f = per_class_f1(confusion(ys[s], fa, n_labels))
                    support = np.bincount(ys[s], minlength=n_labels)
                    for i, lab in enumerate(labels):
                        class_rows.append({"split": s, "probe": probe_name, "seed": seed_tag, "label": lab,
                                           "support": int(support[i]), "causal_f1": f_c[i], "future_f1": f_f[i],
                                           "delta_f1": f_f[i] - f_c[i]})
                    ref_file = str(Path(dict((Path(q).parent.name, q) for _t, q in ref_members)[seed_tag]).resolve())
                    for set_name in sets:
                        info = infos[(set_name, s)]
                        new_rows = arbiter_rows(probe_name, seed_tag, pp, fp, ys[s], s1_pred[s], info["consensus_label"],
                                                info["eligible_consensus2plus"], meetings[s], n_labels, set_name, s, args)
                        # If the causal arbiter is itself a voter in this consensus, its comparison is biased.
                        for r in new_rows:
                            r["causal_arbiter_is_consensus_member"] = ref_file in set_files[set_name]
                        arb_rows += new_rows
        pd.DataFrame(probe_rows).to_csv(args.output_dir / "future_probe.csv", index=False)
        pd.DataFrame(class_rows).to_csv(args.output_dir / "future_probe_per_class.csv", index=False)
        pd.DataFrame(arb_rows).to_csv(args.output_dir / "future_arbiter.csv", index=False)

    write_json(args.output_dir / "analysis_config.json",
               {"protocol": PROTOCOL, "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                "sets": {k: v[0] for k, v in sets.items()}})
    print_report(args.output_dir)


def print_report(out: Path) -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    o = pd.read_csv(out / "oracle_summary.csv")
    cols = ["split", "set", "n_members", "mean_member_accuracy", "mean_member_breaks_per_fix", "mean_pairwise_error_jaccard",
            "any_oracle_repairs", "any_oracle_macro_f1", "consensus2plus_repairs", "consensus2plus_damage",
            "consensus2plus_damage_per_repair"]
    print("\n=== Oracle / consensus (compare capability vs plain seeds at similar member accuracy) ===")
    print(o[[c for c in cols if c in o.columns]].to_string(index=False))
    t = pd.read_csv(out / "transition_ceiling.csv")
    cols = ["split", "set", "consensus_oracle_repairs", "raw_override_net", "pair_only_insample_ceiling_net",
            "pair_x_conf_insample_ceiling_net", "frozen_rule_net", "frozen_rule_net_corrections_ci_low",
            "frozen_rule_net_corrections_ci_high"]
    print("\n=== Transition ceiling (net corrections) ===")
    print(t[[c for c in cols if c in t.columns]].to_string(index=False))
    e = pd.read_csv(out / "ensemble_baseline.csv")
    print("\n=== Causal Stage1 + candidate ensemble (weight chosen on DEV) ===")
    print(e[["split", "set", "selected_on_DEV_by", "weight", "accuracy", "macro_f1", "net_corrections"]].to_string(index=False))
    if (out / "future_arbiter.csv").exists():
        a = pd.read_csv(out / "future_arbiter.csv")
        a = a[a.arbiter != "future_minus_causal"]
        print("\n=== Future-context arbiter test (DIAGNOSTIC, not deployable) ===")
        print(a[["split", "probe", "seed", "consensus_set", "arbiter", "routed", "repairs", "damage",
                 "net_corrections", "causal_arbiter_is_consensus_member"]].to_string(index=False))
    print(f"\nSaved to {out}")


# =============================================================================
# CLI
# =============================================================================

def compare(args: argparse.Namespace) -> None:
    """Standalone comparison of single models (no fusion): metrics, paired meeting bootstrap for
    declared pairs, and every model vs Stage 1. Use it for clean single-factor ablations, e.g.
    long-context vs short-context Longformer, or hierarchy agent vs a plain seed."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.stage1_npz = resolve_npz(args.stage1_npz)
    splits, labels, _ns = load_examples(args.data_path, args.history_size, args.no_progress, args.base_argv)
    L = len(labels)
    l2i = {x: i for i, x in enumerate(labels)}
    sd = {s: SplitData(ids=[e.unique_id for e in splits[s]], y=np.asarray([l2i[e.label] for e in splits[s]]),
                       meetings=np.asarray([e.meeting_id for e in splits[s]])) for s in SPLITS}
    preds = {}
    if args.stage1_npz is not None or args.stage1_checkpoint is not None:
        preds["stage1"] = {s: v.argmax(1) for s, v in stage1_logits(args, sd, labels).items()}
    for spec in args.model:
        name, path = spec.split("=", 1)
        loaded = load_split_npz(Path(path))
        preds[name] = {s: align(loaded[s][0], loaded[s][1], sd[s].ids, path).argmax(1) for s in SPLITS}
    rows, pair_rows, class_rows = [], [], []
    for name, pr in preds.items():
        for s in SPLITS:
            rows.append({"model": name, "split": s, **metrics(sd[s].y, pr[s], L)})
    pairs = [tuple(x.split(":", 1)) for x in args.pair]
    if "stage1" in preds:
        pairs += [(m, "stage1") for m in preds if m != "stage1" and (m, "stage1") not in pairs]
    for a, b in pairs:
        for s in SPLITS:
            bs = paired_meeting_bootstrap(sd[s].y, preds[b][s], preds[a][s], sd[s].meetings, L,
                                          args.bootstrap_samples, args.bootstrap_seed)
            pair_rows.append({"treatment": a, "control": b, "split": s, **bs,
                              **error_overlap(sd[s].y, preds[a][s], preds[b][s])})
            fa = per_class_f1(confusion(sd[s].y, preds[a][s], L))
            fb = per_class_f1(confusion(sd[s].y, preds[b][s], L))
            sup = np.bincount(sd[s].y, minlength=L)
            for i, lab in enumerate(labels):
                class_rows.append({"treatment": a, "control": b, "split": s, "label": lab, "support": int(sup[i]),
                                   "treatment_f1": fa[i], "control_f1": fb[i], "delta_f1": fa[i] - fb[i]})
    group_rows = []
    for spec in args.pair_group:
        gname, body = spec.split("=", 1)
        gpairs = [tuple(x.split(":", 1)) for x in body.split(",") if x.strip()]
        missing = sorted({m for p_ in gpairs for m in p_ if m not in preds})
        if missing:
            raise ValueError(f"--pair-group {gname}: unknown model(s) {missing}")
        for s in SPLITS:
            gb = paired_group_bootstrap(sd[s].y, [(preds[a][s], preds[b][s]) for a, b in gpairs], sd[s].meetings,
                                        L, args.bootstrap_samples, args.bootstrap_seed)
            group_rows.append({"group": gname, "pairs": " ".join(f"{a}:{b}" for a, b in gpairs), "split": s, **gb})
    pd.DataFrame(rows).to_csv(args.output_dir / "standalone_metrics.csv", index=False)
    if group_rows:
        pd.DataFrame(group_rows).to_csv(args.output_dir / "standalone_pair_groups.csv", index=False)
    pr = pd.DataFrame(pair_rows)
    pr.to_csv(args.output_dir / "standalone_pairs.csv", index=False)
    pd.DataFrame(class_rows).to_csv(args.output_dir / "standalone_pairs_per_class.csv", index=False)
    pd.set_option("display.width", 220)
    m = pd.DataFrame(rows)
    m[["accuracy", "macro_f1"]] = (m[["accuracy", "macro_f1"]] * 100).round(2)
    print(m.pivot_table(index="model", columns="split", values=["accuracy", "macro_f1"]).to_string())
    if len(pr):
        pr["dAcc"] = [f"{d*100:+.2f} [{lo*100:.2f}, {hi*100:.2f}]" for d, lo, hi in
                      zip(pr.delta_accuracy, pr.get("delta_accuracy_ci_low", pr.delta_accuracy), pr.get("delta_accuracy_ci_high", pr.delta_accuracy))]
        pr["dMF1"] = [f"{d*100:+.2f} [{lo*100:.2f}, {hi*100:.2f}]" for d, lo, hi in
                      zip(pr.delta_macro_f1, pr.get("delta_macro_f1_ci_low", pr.delta_macro_f1), pr.get("delta_macro_f1_ci_high", pr.delta_macro_f1))]
        print(pr[["treatment", "control", "split", "dAcc", "dMF1"]].to_string(index=False))
    if group_rows:
        gr = pd.DataFrame(group_rows)
        gr["dAcc"] = [f"{d*100:+.2f} [{lo*100:.2f}, {hi*100:.2f}] ({k}/{n} +)" for d, lo, hi, k, n in
                      zip(gr.mean_delta_accuracy, gr.get("mean_delta_accuracy_ci_low", gr.mean_delta_accuracy),
                          gr.get("mean_delta_accuracy_ci_high", gr.mean_delta_accuracy), gr.pairs_positive_accuracy, gr.n_pairs)]
        gr["dMF1"] = [f"{d*100:+.2f} [{lo*100:.2f}, {hi*100:.2f}] ({k}/{n} +)" for d, lo, hi, k, n in
                      zip(gr.mean_delta_macro_f1, gr.get("mean_delta_macro_f1_ci_low", gr.mean_delta_macro_f1),
                          gr.get("mean_delta_macro_f1_ci_high", gr.mean_delta_macro_f1), gr.pairs_positive_macro_f1, gr.n_pairs)]
        gr["errJ"] = gr.mean_pair_error_jaccard.round(3)
        print("\nSeed-averaged paired groups (mean over pairs, shared meeting bootstrap):")
        print(gr[["group", "split", "dAcc", "dMF1", "errJ"]].to_string(index=False))
    print(f"Saved to {args.output_dir}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(q):
        q.add_argument("--data-path", type=Path, default=Path("data/meetings_ICSI"))
        q.add_argument("--output-dir", type=Path, required=True)
        q.add_argument("--history-size", type=int, default=25,
                       help="Serialized history for candidates (25 matches the TM/DS/CF agents).")
        q.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        q.add_argument("--no-progress", action="store_true")
        q.add_argument("--base-module", default=BASE_MODULE,
                       help="Dataset loader module (default MRDA; AMI: experiment_ami_roberta_cascades).")
        q.add_argument("--base-args", default="",
                       help='Extra flags for base.build_parser as ONE quoted string, e.g. "--text-field text --drop-classes Joke".')

    t = sub.add_parser("train-candidates", help="Fine-tune plain DA classifiers (seed control / future probe).")
    common(t)
    t.add_argument("--condition", required=True, help="Name, e.g. plain_h25 or future1_h25.")
    t.add_argument("--future-size", type=int, default=0,
                   help="Following utterances appended to the input. >0 is a NON-DEPLOYABLE diagnostic.")
    t.add_argument("--seeds", nargs="+", type=int, default=[42, 44, 46])
    t.add_argument("--model-name", default="FacebookAI/roberta-base")
    t.add_argument("--max-length", type=int, default=256)
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--learning-rate", type=float, default=2e-5)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--warmup-ratio", type=float, default=0.1)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--eval-batch-size", type=int, default=64)
    t.add_argument("--grad-accum", type=int, default=1)
    t.add_argument("--gradient-clip", type=float, default=1.0)
    t.add_argument("--gradient-checkpointing", action="store_true")
    t.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--select-metric", choices=["macro_f1", "accuracy", "last"], default="macro_f1",
                   help="DEV metric for epoch selection (TEST never selects).")
    t.add_argument("--save-model", action="store_true")
    t.add_argument("--overwrite", action="store_true")

    c = sub.add_parser("compare", help="Standalone single-model comparison with paired meeting bootstrap (CPU).")
    common(c)
    c.add_argument("--model", action="append", default=[], help="NAME=path/to/predictions.npz (repeatable).")
    c.add_argument("--pair", action="append", default=[], help="TREATMENT:CONTROL model names (repeatable).")
    c.add_argument("--pair-group", action="append", default=[],
                   help="NAME=T1:C1,T2:C2,... seed-matched pairs averaged into one effect with a shared meeting "
                        "bootstrap (repeatable), e.g. aux_tm=tm42:plain42,tm44:plain44,tm46:plain46.")
    c.add_argument("--stage1-npz", type=Path, default=None)
    c.add_argument("--stage1-checkpoint", type=Path, default=None)
    c.add_argument("--stage1-history-size", type=int, default=45)
    c.add_argument("--stage1-max-length", type=int, default=512)
    c.add_argument("--batch-size-stage1", type=int, default=8)
    c.add_argument("--bootstrap-samples", type=int, default=1000)
    c.add_argument("--bootstrap-seed", type=int, default=1729)

    a = sub.add_parser("analyze", help="CPU analysis: oracle, transition ceiling, ensemble, future probe.")
    common(a)
    a.add_argument("--stage1-npz", type=Path, default=None,
                   help="Stage-1 inference cache with dev/test ids+logits (e.g. <run>/stage1_inference_cache/inference_*.npz).")
    a.add_argument("--stage1-checkpoint", type=Path, default=None, help="Run Stage-1 inference instead (GPU).")
    a.add_argument("--stage1-history-size", type=int, default=45)
    a.add_argument("--stage1-max-length", type=int, default=512)
    a.add_argument("--batch-size-stage1", type=int, default=8)
    a.add_argument("--capability-cache-dir", type=Path, default=None,
                   help="fully_crossfit_cache_v1 directory; searched for candidate_predictions/*/complete.json.")
    a.add_argument("--capability-seed", type=int, default=42)
    a.add_argument("--capability-scope", default="full_train")
    a.add_argument("--capability-predictions-npz", type=Path, default=None, help="Explicit predictions.npz override.")
    a.add_argument("--capability-ids-npz", type=Path, default=None,
                   help="Stage-1 inference cache from the SAME run (row order of the capability cache). Defaults to --stage1-npz.")
    a.add_argument("--candidate-set", action="append", default=[], help="NAME=DIR (repeatable).")
    a.add_argument("--max-members", type=int, default=3, help="Use the first N seeds of each set (3 matches TM/DS/CF).")
    a.add_argument("--future-reference", type=Path, default=None, help="Causal condition dir matched to the probes.")
    a.add_argument("--future-probe", action="append", default=[], help="NAME=DIR of a future-context condition.")
    a.add_argument("--transition-min-support", type=int, default=5)
    a.add_argument("--transition-margin", type=float, default=0.0)
    a.add_argument("--transition-table-rows", type=int, default=60)
    a.add_argument("--ensemble-weights", nargs="+", type=float, default=[0, 0.1, 0.2, 0.3, 0.4, 0.5])
    a.add_argument("--bootstrap-samples", type=int, default=1000)
    a.add_argument("--bootstrap-seed", type=int, default=1729)
    return p


def main() -> None:
    args = build_parser().parse_args()
    import shlex
    args.base_argv = shlex.split(args.base_args)
    if args.command == "train-candidates":
        if args.future_size < 0:
            raise ValueError("--future-size must be >= 0")
        if args.future_size > 0:
            print("NOTE: future context is a NON-DEPLOYABLE diagnostic (the task is causal).")
        train_candidates(args)
    elif args.command == "compare":
        compare(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
