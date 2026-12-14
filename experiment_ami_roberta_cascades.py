#!/usr/bin/env python3
"""
Experiment with three cascaded dialogue-act classifiers on the AMI scenario-only split.

Stage 1
-------
A previously fine-tuned sequence classifier (e.g. RoBERTa-large) is loaded from
--stage1-checkpoint, frozen, and NEVER updated by this script.

Cascade 1: uncertainty -> full 15-class specialist
--------------------------------------------------
    Frozen Stage 1
       |-- confident  -> Stage-1 label
       `-- uncertain  -> Stage-2 specialist trained on all SA labels

Cascade 2: uncertainty + confusion group -> group specialist
-------------------------------------------------------------
    Frozen Stage 1
       |-- confident / top-1 outside groups -> Stage-1 label
       `-- uncertain and top-1 in group     -> that group's specialist

Each group specialist is trained only on SA examples whose GOLD label is in its
confusion group. Confusion groups are CLI configurable.

Cascade 3: learned router -> logit-augmented specialist
-------------------------------------------------------
    Frozen Stage 1
       -> learned router from Stage-1 probabilities/logits/uncertainty
       |-- keep Stage 1
       `-- route -> Stage-2 RoBERTa whose classifier receives
                    [specialist pooled representation ; frozen Stage-1 logits]

The learned router is trained on SB only, using GroupKFold by meeting to choose
its threshold without touching SC. It is then re-fit on all SB and evaluated once
on SC. By default the router target is "specialist-benefit": route only when the
specialist fixes a Stage-1 error.

AMI protocol
------------
SA: specialist training
SB: specialist checkpoint selection + routing threshold selection / router fitting
SC: final unseen evaluation only

Important methodological note
-----------------------------
If the Stage-1 checkpoint was trained on all SA meetings, Stage-1 logits computed
on SA are in-sample. That does NOT leak SC, but it can make Cascade-3 training
features overconfident relative to unseen data. For a paper-grade Cascade-3 result,
provide out-of-fold SA Stage-1 logits with --sa-oof-stage1-npz. The NPZ must contain:
    ids    : array of record IDs
    logits : float array [n_examples, n_labels] in the global label order

Example
-------
CUDA_VISIBLE_DEVICES=6 python experiment_ami_roberta_cascades.py \
  --sessions-dir data/meetings_all \
  --output-dir results/roberta_cascades_context45 \
  --stage1-checkpoint results/roberta_large_history_ablation_512_ami/context45/best_model \
  --stage2-model-name FacebookAI/roberta-base \
  --history-size 45 \
  --max-length 512 \
  --batch-size 4 \
  --epochs 5 \
  --learning-rate 5e-6 \
  --metric-for-best-model macro_f1 \
  --seed 42 \
  --cascades 1 2 3

Dependencies
------------
python -m pip install torch transformers numpy pandas scikit-learn tqdm
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None


DEFAULT_LABEL_ORDER = [
    "Backchannel",
    "Stall",
    "Fragment",
    "Inform",
    "Elicit-Inform",
    "Suggest",
    "Offer",
    "Elicit-Offer-Or-Suggestion",
    "Assess",
    "Comment-About-Understanding",
    "Elicit-Assessment",
    "Elicit-Comment-Understanding",
    "Be-Positive",
    "Be-Negative",
    "Other",
]

# Starting groups only; tune these empirically on SB / confusion analysis.
DEFAULT_CONFUSION_GROUPS = [
    "Backchannel,Inform,Assess,Comment-About-Understanding,Be-Positive,Other",
    "Elicit-Inform,Suggest,Offer,Elicit-Offer-Or-Suggestion,Elicit-Assessment,Elicit-Comment-Understanding",
]

AMI_SCENARIO_EXCLUDED_MEETINGS = {"IS1002a", "IS1005d"}
AMI_SA_GROUPS = (
    "ES2002", "ES2005", "ES2006", "ES2007", "ES2008", "ES2009", "ES2010",
    "ES2012", "ES2013", "ES2015", "ES2016",
    "IS1000", "IS1001", "IS1002", "IS1003", "IS1004", "IS1005", "IS1006", "IS1007",
    "TS3005", "TS3008", "TS3009", "TS3010", "TS3011", "TS3012",
)
AMI_SB_GROUPS = ("ES2003", "ES2011", "IS1008", "TS3004", "TS3006")
AMI_SC_GROUPS = ("ES2004", "ES2014", "IS1009", "TS3003", "TS3007")


def expand_ami_groups(groups: Sequence[str]) -> List[str]:
    return [
        f"{group}{suffix}"
        for group in groups
        for suffix in "abcd"
        if f"{group}{suffix}" not in AMI_SCENARIO_EXCLUDED_MEETINGS
    ]


AMI_SA_MEETINGS = tuple(expand_ami_groups(AMI_SA_GROUPS))
AMI_SB_MEETINGS = tuple(expand_ami_groups(AMI_SB_GROUPS))
AMI_SC_MEETINGS = tuple(expand_ami_groups(AMI_SC_GROUPS))


@dataclass(frozen=True)
class Example:
    record_id: str
    meeting_id: str
    speaker_id: str
    starttime: float
    endtime: float
    text: str
    input_text: str
    label: str


@dataclass
class Stage1Output:
    ids: List[str]
    y_true: np.ndarray
    logits: np.ndarray
    probabilities: np.ndarray
    prediction: np.ndarray
    max_prob: np.ndarray
    margin: np.ndarray
    entropy: np.ndarray


class TextDataset(Dataset):
    def __init__(
        self,
        examples: Sequence[Example],
        tokenizer: Any,
        label2id: Mapping[str, int],
        max_length: int,
        stage1_logits: Optional[np.ndarray] = None,
    ) -> None:
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.label2id = dict(label2id)
        self.max_length = int(max_length)
        self.stage1_logits = stage1_logits
        if stage1_logits is not None and len(stage1_logits) != len(self.examples):
            raise ValueError("stage1_logits length does not match examples")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self.examples[idx]
        encoded = self.tokenizer(
            ex.input_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoded.items()}
        item["labels"] = torch.tensor(self.label2id[ex.label], dtype=torch.long)
        item["example_index"] = torch.tensor(idx, dtype=torch.long)
        if self.stage1_logits is not None:
            item["stage1_logits"] = torch.tensor(self.stage1_logits[idx], dtype=torch.float32)
        return item


class LogitAugmentedClassifier(nn.Module):
    """Text encoder + frozen Stage-1 logits concatenated before classification."""

    def __init__(self, model_name: str, num_labels: int, stage1_dim: int, dropout: float = 0.1):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        hidden_size = int(getattr(self.config, "hidden_size"))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size + stage1_dim, num_labels)
        self.num_labels = num_labels
        self.stage1_dim = stage1_dim

    def pooled(self, outputs: Any) -> torch.Tensor:
        # RoBERTa sequence classification is driven by the first-token representation;
        # avoid depending on the generic AutoModel pooler, which is not the standard
        # RoBERTaForSequenceClassification head used by the Stage-1 training script.
        return outputs.last_hidden_state[:, 0, :]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        stage1_logits: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.encoder(**kwargs)
        pooled = self.dropout(self.pooled(outputs))
        fused = torch.cat([pooled, stage1_logits], dim=-1)
        return self.classifier(self.dropout(fused))


# -----------------------------------------------------------------------------
# CLI and utilities
# -----------------------------------------------------------------------------


def parse_csv_floats(text: str, allow_none: bool = False) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for raw in text.split(","):
        token = raw.strip().lower()
        if not token:
            continue
        if allow_none and token in {"none", "off", "null"}:
            out.append(None)
        else:
            out.append(float(token))
    if not out:
        raise ValueError(f"No values parsed from {text!r}")
    return out


def parse_confusion_groups(raw_groups: Sequence[str], labels: Sequence[str]) -> List[List[str]]:
    label_set = set(labels)
    groups: List[List[str]] = []
    used: set[str] = set()
    for raw in raw_groups:
        members = [x.strip() for x in raw.split(",") if x.strip()]
        if len(members) < 2:
            raise ValueError(f"Confusion group must contain at least 2 classes: {raw!r}")
        unknown = [x for x in members if x not in label_set]
        if unknown:
            raise ValueError(f"Unknown class(es) in confusion group {raw!r}: {unknown}")
        overlap = used.intersection(members)
        if overlap:
            raise ValueError(
                "Confusion groups must be disjoint for deterministic routing. "
                f"Repeated labels: {sorted(overlap)}"
            )
        used.update(members)
        groups.append(members)
    return groups


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="AMI three-cascade experiment with a frozen Stage-1 dialogue-act model."
    )

    # Core data/model arguments. These deliberately mirror the CLI style of the
    # original AMI training script rather than depending on a saved run_config.json.
    p.add_argument("--sessions-dir", type=Path, default=Path("data/meetings_all"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--stage1-checkpoint",
        type=Path,
        required=True,
        help=(
            "Fine-tuned 15-class Stage-1 checkpoint (e.g. the previous "
            "context45/best_model directory). It is always frozen."
        ),
    )
    p.add_argument(
        "--stage2-model-name",
        default="FacebookAI/roberta-base",
        help=(
            "Backbone/checkpoint used to initialize Stage-2 specialists. "
            "Default: FacebookAI/roberta-base."
        ),
    )

    p.add_argument("--label-field", default="intention_class")
    p.add_argument("--text-field", default="text")
    p.add_argument("--speaker-field", default="speaker_id")
    p.add_argument("--id-field", default="id")
    p.add_argument("--start-field", default="starttime")
    p.add_argument("--end-field", default="endtime")
    p.add_argument("--classes", nargs="+", default=DEFAULT_LABEL_ORDER)

    p.add_argument("--history-size", type=int, default=45)
    p.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Default max token length for both Stage 1 and Stage 2.",
    )
    p.add_argument(
        "--stage1-max-length",
        type=int,
        default=None,
        help="Optional override for Stage 1; otherwise --max-length is used.",
    )
    p.add_argument(
        "--stage2-max-length",
        type=int,
        default=None,
        help="Optional override for Stage 2; otherwise --max-length is used.",
    )

    p.add_argument("--cascades", nargs="+", type=int, choices=[1, 2, 3], default=[1, 2, 3])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--num-workers", type=int, default=0)

    # Common training flags match the previous script. Optional per-stage batch
    # overrides are provided for GPU-memory tuning.
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument(
        "--batch-size-stage1",
        type=int,
        default=None,
        help="Optional Stage-1 inference batch-size override.",
    )
    p.add_argument(
        "--batch-size-stage2",
        type=int,
        default=None,
        help="Optional Stage-2 training/inference batch-size override.",
    )
    p.add_argument("--epochs", "--epochs-stage2", dest="epochs_stage2", type=int, default=5)
    p.add_argument(
        "--learning-rate",
        "--learning-rate-stage2",
        dest="learning_rate_stage2",
        type=float,
        default=5e-6,
    )
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--gradient-clip", type=float, default=1.0)
    p.add_argument("--early-stopping-patience", type=int, default=3)
    p.add_argument(
        "--metric-for-best-model",
        choices=["macro_f1", "weighted_f1", "accuracy"],
        default="macro_f1",
    )
    p.add_argument(
        "--stage2-class-weights",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p.add_argument("--no-progress", action="store_true")

    # Uncertainty routing. "none" in a tuning grid disables that criterion.
    p.add_argument("--uncertainty-rule", choices=["any", "all"], default="any")
    p.add_argument("--max-prob-threshold", type=float, default=0.70)
    p.add_argument("--margin-threshold", type=float, default=0.15)
    p.add_argument("--entropy-threshold", type=float, default=1.20)
    p.add_argument(
        "--tune-uncertainty-on-sb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tune uncertainty thresholds on SB separately for Cascade 1 and 2.",
    )
    p.add_argument("--max-prob-grid", default="none,0.50,0.60,0.70,0.80")
    p.add_argument("--margin-grid", default="none,0.05,0.10,0.15,0.20")
    p.add_argument("--entropy-grid", default="none,0.80,1.00,1.20,1.40")

    p.add_argument(
        "--confusion-group",
        action="append",
        default=None,
        help=(
            "Cascade-2 group as comma-separated labels. Repeat this option for multiple groups. "
            "Groups must be disjoint."
        ),
    )

    # Cascade 3 learned router.
    p.add_argument("--router-cv-folds", type=int, default=5)
    p.add_argument(
        "--router-target",
        choices=["specialist-benefit", "stage1-error"],
        default="specialist-benefit",
    )
    p.add_argument("--router-threshold", type=float, default=None)
    p.add_argument("--router-threshold-grid", default="0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90")
    p.add_argument(
        "--sa-oof-stage1-npz",
        type=Path,
        default=None,
        help="Optional OOF SA logits NPZ with arrays 'ids' and 'logits' for rigorous Cascade-3 training.",
    )
    p.add_argument("--cascade3-dropout", type=float, default=0.10)

    p.add_argument("--save-stage1-logits", action=argparse.BooleanOptionalAction, default=True)
    return p


def parse_args() -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args()

    if args.history_size < 0:
        parser.error("--history-size must be non-negative")
    if args.max_length <= 0:
        parser.error("--max-length must be positive")

    # Resolve common CLI values into the stage-specific names used internally.
    if args.stage1_max_length is None:
        args.stage1_max_length = args.max_length
    if args.stage2_max_length is None:
        args.stage2_max_length = args.max_length
    if args.batch_size_stage1 is None:
        args.batch_size_stage1 = args.batch_size
    if args.batch_size_stage2 is None:
        args.batch_size_stage2 = args.batch_size

    return args

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(value: str) -> torch.device:
    if value == "cpu":
        return torch.device("cpu")
    if value == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def prog(iterable: Iterable[Any], *, desc: str, disable: bool, total: Optional[int] = None):
    if tqdm is None or disable:
        return iterable
    return tqdm(iterable, desc=desc, total=total, dynamic_ncols=True)


def safe_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value).strip()


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# -----------------------------------------------------------------------------
# Data: same AMI split and same serialized context convention as the prior script
# -----------------------------------------------------------------------------

RECORD_CONTAINER_KEYS = (
    "records", "data", "items", "utterances", "dialogue_acts", "dialogueActs", "segments", "turns"
)


def extract_records(obj: Any, path: Path) -> List[Dict[str, Any]]:
    if isinstance(obj, list):
        records = obj
    elif isinstance(obj, dict):
        records = None
        for key in RECORD_CONTAINER_KEYS:
            if isinstance(obj.get(key), list):
                records = obj[key]
                break
        if records is None and obj and all(isinstance(v, dict) for v in obj.values()):
            records = list(obj.values())
        if records is None:
            raise ValueError(f"Could not locate record list in {path}")
    else:
        raise ValueError(f"Unexpected JSON top-level type in {path}: {type(obj).__name__}")
    if not all(isinstance(x, dict) for x in records):
        raise ValueError(f"All records in {path} must be objects")
    return list(records)


def build_context_input(history: Sequence[Tuple[str, str]], current_speaker: str, current_text: str) -> str:
    n = len(history)
    lines = [
        f"[{idx - n}] {speaker or 'UNK'} : {utterance}"
        for idx, (speaker, utterance) in enumerate(history)
    ]
    lines.append(f'"current" {current_speaker or "UNK"} : {current_text}')
    return "\n".join(lines)


def load_meeting(path: Path, args: argparse.Namespace, allowed: set[str]) -> List[Example]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    records = sorted(
        extract_records(obj, path),
        key=lambda r: (
            safe_float(r.get(args.start_field), 0.0),
            safe_float(r.get(args.end_field), 0.0),
            safe_str(r.get(args.id_field), ""),
        ),
    )
    history: deque[Tuple[str, str]] = deque(maxlen=args.history_size)
    examples: List[Example] = []
    for idx, record in enumerate(records):
        label = safe_str(record.get(args.label_field))
        text = safe_str(record.get(args.text_field))
        speaker = safe_str(record.get(args.speaker_field), "UNK") or "UNK"
        if label in allowed and text:
            examples.append(
                Example(
                    record_id=safe_str(record.get(args.id_field), f"{path.stem}_{idx}"),
                    meeting_id=path.stem,
                    speaker_id=speaker,
                    starttime=safe_float(record.get(args.start_field), 0.0),
                    endtime=safe_float(record.get(args.end_field), 0.0),
                    text=text,
                    input_text=build_context_input(list(history), speaker, text),
                    label=label,
                )
            )
        # Match the previous script: any nonempty utterance can be context.
        if text:
            history.append((speaker, text))
    return examples


def load_splits(args: argparse.Namespace) -> Dict[str, List[Example]]:
    files = sorted(args.sessions_dir.glob("*.json"))
    if not files:
        raise ValueError(f"No immediate *.json files found in {args.sessions_dir}")
    by_id = {p.stem: p for p in files}
    expected = set(AMI_SA_MEETINGS) | set(AMI_SB_MEETINGS) | set(AMI_SC_MEETINGS)
    missing = sorted(expected - set(by_id))
    if missing:
        raise ValueError("Missing AMI scenario meetings: " + ", ".join(missing))

    labels = set(args.classes)
    result: Dict[str, List[Example]] = {}
    for split, meeting_ids in {
        "SA": AMI_SA_MEETINGS,
        "SB": AMI_SB_MEETINGS,
        "SC": AMI_SC_MEETINGS,
    }.items():
        rows: List[Example] = []
        for mid in prog(meeting_ids, desc=f"Load {split}", disable=args.no_progress, total=len(meeting_ids)):
            rows.extend(load_meeting(by_id[mid], args, labels))
        result[split] = rows
        print(f"{split}: {len(rows)} examples from {len(meeting_ids)} meetings")
    return result


# -----------------------------------------------------------------------------
# Metrics / predictions / uncertainty
# -----------------------------------------------------------------------------


def metrics_from_predictions(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[str]) -> Dict[str, Any]:
    ids = list(range(len(labels)))
    report = classification_report(
        y_true,
        y_pred,
        labels=ids,
        target_names=list(labels),
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=ids, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=ids, average="weighted", zero_division=0)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
    }


def summarize_metrics(name: str, metrics: Mapping[str, Any], route_rate: Optional[float] = None) -> Dict[str, Any]:
    row = {
        "system": name,
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "weighted_f1": float(metrics["weighted_f1"]),
    }
    if route_rate is not None:
        row["route_rate"] = float(route_rate)
    return row


def stable_entropy(probabilities: np.ndarray) -> np.ndarray:
    p = np.clip(probabilities, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def make_stage1_output(ids: List[str], y_true: np.ndarray, logits: np.ndarray) -> Stage1Output:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    pred = probs.argmax(axis=1)
    sorted_probs = np.sort(probs, axis=1)
    max_prob = sorted_probs[:, -1]
    margin = sorted_probs[:, -1] - sorted_probs[:, -2]
    return Stage1Output(
        ids=ids,
        y_true=y_true,
        logits=logits,
        probabilities=probs,
        prediction=pred,
        max_prob=max_prob,
        margin=margin,
        entropy=stable_entropy(probs),
    )


def uncertainty_mask(
    s1: Stage1Output,
    max_prob_threshold: Optional[float],
    margin_threshold: Optional[float],
    entropy_threshold: Optional[float],
    rule: str,
) -> np.ndarray:
    criteria: List[np.ndarray] = []
    if max_prob_threshold is not None:
        criteria.append(s1.max_prob < max_prob_threshold)
    if margin_threshold is not None:
        criteria.append(s1.margin < margin_threshold)
    if entropy_threshold is not None:
        criteria.append(s1.entropy > entropy_threshold)
    if not criteria:
        return np.zeros(len(s1.y_true), dtype=bool)
    stack = np.vstack(criteria)
    return stack.any(axis=0) if rule == "any" else stack.all(axis=0)


def intervention_stats(y_true: np.ndarray, stage1_pred: np.ndarray, final_pred: np.ndarray, routed: np.ndarray) -> Dict[str, Any]:
    before = stage1_pred == y_true
    after = final_pred == y_true
    wrong_to_right = int(np.sum(routed & (~before) & after))
    right_to_wrong = int(np.sum(routed & before & (~after)))
    routed_n = int(routed.sum())
    return {
        "routed": routed_n,
        "route_rate": float(routed.mean()),
        "wrong_to_right": wrong_to_right,
        "right_to_wrong": right_to_wrong,
        "net_corrections": wrong_to_right - right_to_wrong,
        "beneficial_intervention_rate": float(wrong_to_right / routed_n) if routed_n else 0.0,
    }


def save_predictions_csv(
    path: Path,
    examples: Sequence[Example],
    labels: Sequence[str],
    s1: Stage1Output,
    final_pred: np.ndarray,
    routed: np.ndarray,
    specialist_pred: Optional[np.ndarray] = None,
    router_probability: Optional[np.ndarray] = None,
    group_index: Optional[np.ndarray] = None,
) -> None:
    rows: List[Dict[str, Any]] = []
    for i, ex in enumerate(examples):
        row = {
            "id": ex.record_id,
            "meeting_id": ex.meeting_id,
            "speaker_id": ex.speaker_id,
            "starttime": ex.starttime,
            "endtime": ex.endtime,
            "text": ex.text,
            "gold": labels[int(s1.y_true[i])],
            "stage1_prediction": labels[int(s1.prediction[i])],
            "stage1_max_prob": float(s1.max_prob[i]),
            "stage1_margin": float(s1.margin[i]),
            "stage1_entropy": float(s1.entropy[i]),
            "routed": bool(routed[i]),
            "final_prediction": labels[int(final_pred[i])],
        }
        if specialist_pred is not None:
            row["specialist_prediction"] = labels[int(specialist_pred[i])]
        if router_probability is not None:
            row["router_probability"] = float(router_probability[i])
        if group_index is not None:
            row["confusion_group_index"] = int(group_index[i]) if group_index[i] >= 0 else -1
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def save_stage1_npz(path: Path, output: Stage1Output) -> None:
    np.savez_compressed(
        path,
        ids=np.asarray(output.ids),
        y_true=output.y_true,
        logits=output.logits,
        probabilities=output.probabilities,
        prediction=output.prediction,
        max_prob=output.max_prob,
        margin=output.margin,
        entropy=output.entropy,
    )


# -----------------------------------------------------------------------------
# Stage 1 frozen inference
# -----------------------------------------------------------------------------


def resolve_stage1_column_order(model: nn.Module, labels: Sequence[str]) -> List[int]:
    label2id = getattr(model.config, "label2id", None) or {}
    if set(label2id.keys()) == set(labels):
        return [int(label2id[label]) for label in labels]
    if int(getattr(model.config, "num_labels", -1)) != len(labels):
        raise ValueError(
            f"Stage-1 checkpoint has num_labels={getattr(model.config, 'num_labels', None)} "
            f"but experiment has {len(labels)} labels."
        )
    print(
        "WARNING: Stage-1 config label names do not exactly match the requested labels. "
        "Assuming checkpoint column order equals --classes order."
    )
    return list(range(len(labels)))


@torch.no_grad()
def run_stage1(
    model: nn.Module,
    tokenizer: Any,
    examples: Sequence[Example],
    labels: Sequence[str],
    max_length: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    disable_progress: bool,
    description: str,
) -> Stage1Output:
    label2id = {x: i for i, x in enumerate(labels)}
    ds = TextDataset(examples, tokenizer, label2id, max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    column_order = resolve_stage1_column_order(model, labels)
    ys: List[int] = []
    logits_all: List[np.ndarray] = []
    model.eval()
    for batch in prog(loader, desc=description, disable=disable_progress, total=len(loader)):
        labels_tensor = batch.pop("labels")
        batch.pop("example_index")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits[:, column_order]
        ys.extend(labels_tensor.tolist())
        logits_all.append(logits.detach().cpu().numpy())
    return make_stage1_output(
        ids=[x.record_id for x in examples],
        y_true=np.asarray(ys, dtype=np.int64),
        logits=np.concatenate(logits_all, axis=0),
    )


def load_oof_sa_logits(path: Path, examples: Sequence[Example], n_labels: int) -> np.ndarray:
    data = np.load(path, allow_pickle=False)
    ids = [str(x) for x in data["ids"].tolist()]
    logits = np.asarray(data["logits"], dtype=np.float32)
    if logits.ndim != 2 or logits.shape[1] != n_labels:
        raise ValueError(f"OOF logits must have shape [N,{n_labels}], got {logits.shape}")
    by_id = {rid: logits[i] for i, rid in enumerate(ids)}
    missing = [ex.record_id for ex in examples if ex.record_id not in by_id]
    if missing:
        raise ValueError(f"OOF NPZ is missing {len(missing)} SA IDs; first few: {missing[:10]}")
    return np.stack([by_id[ex.record_id] for ex in examples], axis=0)


# -----------------------------------------------------------------------------
# Stage 2 training / prediction
# -----------------------------------------------------------------------------


def class_weight_tensor(examples: Sequence[Example], label2id: Mapping[str, int], device: torch.device) -> torch.Tensor:
    counts = Counter(ex.label for ex in examples)
    total = sum(counts.values())
    k = len(label2id)
    w = torch.zeros(k, dtype=torch.float32)
    for label, idx in label2id.items():
        count = counts.get(label, 0)
        if count > 0:
            w[idx] = total / (k * count)
    return w.to(device)


def make_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    grouped = [
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and not any(x in n for x in no_decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and any(x in n for x in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    return torch.optim.AdamW(grouped, lr=lr)


def forward_logits(model: nn.Module, batch: Dict[str, torch.Tensor], augmented: bool) -> torch.Tensor:
    if augmented:
        s1 = batch.pop("stage1_logits")
        return model(stage1_logits=s1, **batch)
    return model(**batch).logits


def train_specialist(
    *,
    name: str,
    model_name: str,
    train_examples: Sequence[Example],
    val_examples: Sequence[Example],
    labels: Sequence[str],
    output_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    augmented: bool = False,
    train_stage1_logits: Optional[np.ndarray] = None,
    val_stage1_logits: Optional[np.ndarray] = None,
) -> Tuple[nn.Module, Any, Dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    label2id = {x: i for i, x in enumerate(labels)}
    id2label = {i: x for x, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokenizer.truncation_side = "left"

    if augmented:
        if train_stage1_logits is None or val_stage1_logits is None:
            raise ValueError("Augmented specialist requires Stage-1 logits")
        model: nn.Module = LogitAugmentedClassifier(
            model_name,
            num_labels=len(labels),
            stage1_dim=train_stage1_logits.shape[1],
            dropout=args.cascade3_dropout,
        )
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=len(labels),
            id2label=id2label,
            label2id=label2id,
        )
    model.to(device)

    train_ds = TextDataset(
        train_examples,
        tokenizer,
        label2id,
        args.stage2_max_length,
        stage1_logits=train_stage1_logits,
    )
    val_ds = TextDataset(
        val_examples,
        tokenizer,
        label2id,
        args.stage2_max_length,
        stage1_logits=val_stage1_logits,
    )
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size_stage2,
        shuffle=True,
        generator=g,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size_stage2,
        shuffle=False,
        num_workers=args.num_workers,
    )

    optimizer = make_optimizer(model, args.learning_rate_stage2, args.weight_decay)
    steps = max(1, len(train_loader) * args.epochs_stage2)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(args.warmup_ratio * steps),
        num_training_steps=steps,
    )
    weights = class_weight_tensor(train_examples, label2id, device) if args.stage2_class_weights else None

    best = -math.inf
    best_epoch = -1
    stale = 0
    history: List[Dict[str, Any]] = []
    checkpoint_path = output_dir / ("augmented_state.pt" if augmented else "best_model")

    for epoch in range(1, args.epochs_stage2 + 1):
        model.train()
        total_loss = 0.0
        n_steps = 0
        for batch in prog(
            train_loader,
            desc=f"{name} train e{epoch}",
            disable=args.no_progress,
            total=len(train_loader),
        ):
            labels_tensor = batch.pop("labels").to(device)
            batch.pop("example_index")
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            logits = forward_logits(model, batch, augmented)
            loss = torch.nn.functional.cross_entropy(logits, labels_tensor, weight=weights)
            loss.backward()
            if args.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())
            n_steps += 1

        y_true, y_pred, _ = predict_specialist(
            model=model,
            tokenizer=tokenizer,
            examples=val_examples,
            labels=labels,
            max_length=args.stage2_max_length,
            batch_size=args.batch_size_stage2,
            num_workers=args.num_workers,
            device=device,
            disable_progress=args.no_progress,
            description=f"{name} val e{epoch}",
            augmented=augmented,
            stage1_logits=val_stage1_logits,
        )
        val_metrics = metrics_from_predictions(y_true, y_pred, labels)
        selected = float(val_metrics[args.metric_for_best_model])
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(n_steps, 1),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_weighted_f1": val_metrics["weighted_f1"],
            }
        )
        print(
            f"{name} epoch {epoch}: loss={history[-1]['train_loss']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )
        if selected > best:
            best = selected
            best_epoch = epoch
            stale = 0
            if augmented:
                torch.save(model.state_dict(), checkpoint_path)
                tokenizer.save_pretrained(output_dir / "tokenizer")
                with (output_dir / "model_meta.json").open("w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "model_name": model_name,
                            "labels": list(labels),
                            "stage1_dim": int(train_stage1_logits.shape[1]),
                            "dropout": args.cascade3_dropout,
                        },
                        f,
                        indent=2,
                    )
            else:
                model.save_pretrained(checkpoint_path)
                tokenizer.save_pretrained(checkpoint_path)
        else:
            stale += 1
            if stale >= args.early_stopping_patience:
                break

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    if best_epoch < 0:
        raise RuntimeError(f"No checkpoint selected for {name}")

    # Reload best checkpoint.
    if augmented:
        best_model = LogitAugmentedClassifier(
            model_name,
            num_labels=len(labels),
            stage1_dim=int(train_stage1_logits.shape[1]),
            dropout=args.cascade3_dropout,
        )
        best_model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    else:
        best_model = AutoModelForSequenceClassification.from_pretrained(checkpoint_path)
    best_model.to(device)
    best_model.eval()
    return best_model, tokenizer, {"best_epoch": best_epoch, "best_validation_metric": best}


@torch.no_grad()
def predict_specialist(
    *,
    model: nn.Module,
    tokenizer: Any,
    examples: Sequence[Example],
    labels: Sequence[str],
    max_length: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    disable_progress: bool,
    description: str,
    augmented: bool = False,
    stage1_logits: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    label2id = {x: i for i, x in enumerate(labels)}
    ds = TextDataset(examples, tokenizer, label2id, max_length, stage1_logits=stage1_logits)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    y_true: List[int] = []
    pred: List[int] = []
    logits_all: List[np.ndarray] = []
    model.eval()
    for batch in prog(loader, desc=description, disable=disable_progress, total=len(loader)):
        labels_tensor = batch.pop("labels")
        batch.pop("example_index")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = forward_logits(model, batch, augmented)
        y_true.extend(labels_tensor.tolist())
        pred.extend(logits.argmax(dim=-1).cpu().tolist())
        logits_all.append(logits.cpu().numpy())
    return (
        np.asarray(y_true, dtype=np.int64),
        np.asarray(pred, dtype=np.int64),
        np.concatenate(logits_all, axis=0),
    )


# -----------------------------------------------------------------------------
# Routing threshold tuning
# -----------------------------------------------------------------------------


def apply_full_specialist(
    s1: Stage1Output,
    specialist_pred: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    out = s1.prediction.copy()
    out[mask] = specialist_pred[mask]
    return out


def tune_uncertainty_thresholds(
    *,
    s1: Stage1Output,
    specialist_pred: np.ndarray,
    labels: Sequence[str],
    args: argparse.Namespace,
    eligible_mask: Optional[np.ndarray] = None,
) -> Tuple[Tuple[Optional[float], Optional[float], Optional[float]], Dict[str, Any]]:
    max_grid = parse_csv_floats(args.max_prob_grid, allow_none=True)
    margin_grid = parse_csv_floats(args.margin_grid, allow_none=True)
    entropy_grid = parse_csv_floats(args.entropy_grid, allow_none=True)
    best_tuple: Optional[Tuple[Optional[float], Optional[float], Optional[float]]] = None
    best_metrics: Optional[Dict[str, Any]] = None
    best_rate = math.inf

    for a in max_grid:
        for b in margin_grid:
            for c in entropy_grid:
                if a is None and b is None and c is None:
                    continue
                mask = uncertainty_mask(s1, a, b, c, args.uncertainty_rule)
                if eligible_mask is not None:
                    mask &= eligible_mask
                final = apply_full_specialist(s1, specialist_pred, mask)
                m = metrics_from_predictions(s1.y_true, final, labels)
                rate = float(mask.mean())
                score = float(m[args.metric_for_best_model])
                if (
                    best_metrics is None
                    or score > float(best_metrics[args.metric_for_best_model]) + 1e-12
                    or (
                        abs(score - float(best_metrics[args.metric_for_best_model])) <= 1e-12
                        and rate < best_rate
                    )
                ):
                    best_tuple = (a, b, c)
                    best_metrics = m
                    best_rate = rate
    assert best_tuple is not None and best_metrics is not None
    return best_tuple, best_metrics


def fixed_uncertainty_tuple(args: argparse.Namespace) -> Tuple[float, float, float]:
    return (args.max_prob_threshold, args.margin_threshold, args.entropy_threshold)


# -----------------------------------------------------------------------------
# Cascade 2 group specialists
# -----------------------------------------------------------------------------


def subset_examples_with_indices(examples: Sequence[Example], allowed: set[str]) -> Tuple[List[Example], np.ndarray]:
    indices = np.asarray([i for i, ex in enumerate(examples) if ex.label in allowed], dtype=np.int64)
    return [examples[i] for i in indices], indices


def top1_group_index(stage1_pred: np.ndarray, labels: Sequence[str], groups: Sequence[Sequence[str]]) -> np.ndarray:
    label_to_group: Dict[str, int] = {}
    for gidx, group in enumerate(groups):
        for label in group:
            label_to_group[label] = gidx
    out = np.full(len(stage1_pred), -1, dtype=np.int64)
    for i, pred_id in enumerate(stage1_pred):
        out[i] = label_to_group.get(labels[int(pred_id)], -1)
    return out


# -----------------------------------------------------------------------------
# Cascade 3 learned router
# -----------------------------------------------------------------------------


def router_features(s1: Stage1Output) -> np.ndarray:
    # Raw logits + probabilities + summary uncertainty signals + top-1 one-hot.
    n, k = s1.probabilities.shape
    one_hot = np.zeros((n, k), dtype=np.float32)
    one_hot[np.arange(n), s1.prediction] = 1.0
    return np.concatenate(
        [
            s1.logits.astype(np.float32),
            s1.probabilities.astype(np.float32),
            s1.max_prob[:, None].astype(np.float32),
            s1.margin[:, None].astype(np.float32),
            s1.entropy[:, None].astype(np.float32),
            one_hot,
        ],
        axis=1,
    )


def new_router(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )


def safe_fit_router(model: Pipeline, x: np.ndarray, y: np.ndarray) -> Optional[Pipeline]:
    if len(np.unique(y)) < 2:
        return None
    model.fit(x, y)
    return model


def router_probability(model: Optional[Pipeline], x: np.ndarray, fallback: float) -> np.ndarray:
    if model is None:
        return np.full(len(x), fallback, dtype=np.float64)
    classes = list(model.named_steps["clf"].classes_)
    probs = model.predict_proba(x)
    if 1 not in classes:
        return np.zeros(len(x), dtype=np.float64)
    return probs[:, classes.index(1)]


def make_router_target(
    y_true: np.ndarray,
    stage1_pred: np.ndarray,
    specialist_pred: np.ndarray,
    mode: str,
) -> np.ndarray:
    if mode == "stage1-error":
        return (stage1_pred != y_true).astype(np.int64)
    # Route only where specialist fixes Stage 1. Both-correct is deliberately 0 to save compute.
    return ((stage1_pred != y_true) & (specialist_pred == y_true)).astype(np.int64)


def oof_router_probabilities(
    *,
    x: np.ndarray,
    target: np.ndarray,
    meeting_groups: Sequence[str],
    folds: int,
    seed: int,
) -> np.ndarray:
    unique_groups = np.unique(np.asarray(meeting_groups))
    n_splits = min(folds, len(unique_groups))
    if n_splits < 2:
        raise ValueError("Need at least 2 distinct SB meetings for router GroupKFold")
    gkf = GroupKFold(n_splits=n_splits)
    out = np.zeros(len(target), dtype=np.float64)
    groups_arr = np.asarray(meeting_groups)
    for fold, (tr, va) in enumerate(gkf.split(x, target, groups_arr), start=1):
        model = safe_fit_router(new_router(seed + fold), x[tr], target[tr])
        fallback = float(target[tr].mean()) if len(tr) else 0.0
        out[va] = router_probability(model, x[va], fallback)
    return out


def tune_router_threshold(
    probs: np.ndarray,
    s1: Stage1Output,
    specialist_pred: np.ndarray,
    labels: Sequence[str],
    threshold_grid: Sequence[float],
    metric_name: str,
) -> Tuple[float, Dict[str, Any]]:
    best_t = 0.5
    best_m: Optional[Dict[str, Any]] = None
    best_rate = math.inf
    for t in threshold_grid:
        routed = probs >= t
        final = apply_full_specialist(s1, specialist_pred, routed)
        m = metrics_from_predictions(s1.y_true, final, labels)
        rate = float(routed.mean())
        score = float(m[metric_name])
        if (
            best_m is None
            or score > float(best_m[metric_name]) + 1e-12
            or (abs(score - float(best_m[metric_name])) <= 1e-12 and rate < best_rate)
        ):
            best_t, best_m, best_rate = float(t), m, rate
    assert best_m is not None
    return best_t, best_m


# -----------------------------------------------------------------------------
# Main experiment
# -----------------------------------------------------------------------------


def write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    labels = [str(x).strip() for x in args.classes if str(x).strip()]
    if len(labels) != len(set(labels)):
        raise ValueError("--classes contains duplicates")
    label2id = {x: i for i, x in enumerate(labels)}

    raw_groups = args.confusion_group if args.confusion_group else DEFAULT_CONFUSION_GROUPS
    confusion_groups = parse_confusion_groups(raw_groups, labels)

    print("=" * 88)
    print("CONFIG")
    print("=" * 88)
    print(f"Device: {device}")
    print(f"Stage-1 checkpoint: {args.stage1_checkpoint}")
    print(f"Stage-2 model: {args.stage2_model_name}")
    print(f"History size: {args.history_size}")
    print(f"Stage-1 max length: {args.stage1_max_length}")
    print(f"Stage-2 max length: {args.stage2_max_length}")
    print(f"Cascades: {args.cascades}")
    print(f"Confusion groups: {confusion_groups}")

    config_dump = vars(args).copy()
    config_dump = {k: str(v) if isinstance(v, Path) else v for k, v in config_dump.items()}
    config_dump["labels"] = labels
    config_dump["resolved_confusion_groups"] = confusion_groups
    write_json(args.output_dir / "cascade_config.json", config_dump)

    splits = load_splits(args)
    sa, sb, sc = splits["SA"], splits["SB"], splits["SC"]

    # Frozen Stage 1.
    stage1_tokenizer = AutoTokenizer.from_pretrained(args.stage1_checkpoint, use_fast=True)
    stage1_tokenizer.truncation_side = "left"
    stage1_model = AutoModelForSequenceClassification.from_pretrained(args.stage1_checkpoint)
    for p in stage1_model.parameters():
        p.requires_grad_(False)
    stage1_model.to(device)
    stage1_model.eval()

    stage1_outputs: Dict[str, Stage1Output] = {}
    for split_name, examples in [("SA", sa), ("SB", sb), ("SC", sc)]:
        out = run_stage1(
            stage1_model,
            stage1_tokenizer,
            examples,
            labels,
            args.stage1_max_length,
            args.batch_size_stage1,
            args.num_workers,
            device,
            args.no_progress,
            f"Stage1 {split_name}",
        )
        stage1_outputs[split_name] = out
        if args.save_stage1_logits:
            save_stage1_npz(args.output_dir / f"stage1_{split_name.lower()}.npz", out)

    s1_sa, s1_sb, s1_sc = stage1_outputs["SA"], stage1_outputs["SB"], stage1_outputs["SC"]
    baseline_sb = metrics_from_predictions(s1_sb.y_true, s1_sb.prediction, labels)
    baseline_sc = metrics_from_predictions(s1_sc.y_true, s1_sc.prediction, labels)
    write_json(args.output_dir / "baseline_stage1_sb.json", baseline_sb)
    write_json(args.output_dir / "baseline_stage1_sc.json", baseline_sc)

    summary_rows = [summarize_metrics("Stage1_baseline_SC", baseline_sc, route_rate=0.0)]
    all_results: Dict[str, Any] = {
        "baseline": {"SB": baseline_sb, "SC": baseline_sc},
        "cascades": {},
    }

    # ------------------------------------------------------------------
    # Cascade 1: uncertainty -> full-class specialist
    # ------------------------------------------------------------------
    if 1 in args.cascades:
        c1_dir = args.output_dir / "cascade1_full_specialist"
        model1, tok1, train_info1 = train_specialist(
            name="Cascade1 specialist",
            model_name=args.stage2_model_name,
            train_examples=sa,
            val_examples=sb,
            labels=labels,
            output_dir=c1_dir,
            args=args,
            device=device,
            augmented=False,
        )
        _, c1_sb_pred, _ = predict_specialist(
            model=model1, tokenizer=tok1, examples=sb, labels=labels,
            max_length=args.stage2_max_length, batch_size=args.batch_size_stage2,
            num_workers=args.num_workers, device=device, disable_progress=args.no_progress,
            description="Cascade1 specialist SB",
        )
        _, c1_sc_pred, _ = predict_specialist(
            model=model1, tokenizer=tok1, examples=sc, labels=labels,
            max_length=args.stage2_max_length, batch_size=args.batch_size_stage2,
            num_workers=args.num_workers, device=device, disable_progress=args.no_progress,
            description="Cascade1 specialist SC",
        )

        if args.tune_uncertainty_on_sb:
            thresholds1, _ = tune_uncertainty_thresholds(
                s1=s1_sb,
                specialist_pred=c1_sb_pred,
                labels=labels,
                args=args,
            )
        else:
            thresholds1 = fixed_uncertainty_tuple(args)

        c1_sb_mask = uncertainty_mask(s1_sb, *thresholds1, args.uncertainty_rule)
        c1_sc_mask = uncertainty_mask(s1_sc, *thresholds1, args.uncertainty_rule)
        c1_sb_final = apply_full_specialist(s1_sb, c1_sb_pred, c1_sb_mask)
        c1_sc_final = apply_full_specialist(s1_sc, c1_sc_pred, c1_sc_mask)
        c1_sb_metrics = metrics_from_predictions(s1_sb.y_true, c1_sb_final, labels)
        c1_sc_metrics = metrics_from_predictions(s1_sc.y_true, c1_sc_final, labels)
        c1_stats = intervention_stats(s1_sc.y_true, s1_sc.prediction, c1_sc_final, c1_sc_mask)
        save_predictions_csv(
            c1_dir / "predictions_sc.csv", sc, labels, s1_sc, c1_sc_final, c1_sc_mask, c1_sc_pred
        )
        payload1 = {
            "train_info": train_info1,
            "routing_thresholds": {
                "max_prob": thresholds1[0], "margin": thresholds1[1], "entropy": thresholds1[2],
                "rule": args.uncertainty_rule,
            },
            "SB": c1_sb_metrics,
            "SC": c1_sc_metrics,
            "SC_intervention": c1_stats,
        }
        write_json(c1_dir / "results.json", payload1)
        all_results["cascades"]["cascade1"] = payload1
        summary_rows.append(summarize_metrics("Cascade1_SC", c1_sc_metrics, c1_stats["route_rate"]))

        del model1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Cascade 2: uncertainty + Stage-1 top-1 confusion group -> group model
    # ------------------------------------------------------------------
    if 2 in args.cascades:
        c2_dir = args.output_dir / "cascade2_confusion_specialists"
        c2_dir.mkdir(parents=True, exist_ok=True)
        group_models: List[nn.Module] = []
        group_tokenizers: List[Any] = []
        group_infos: List[Dict[str, Any]] = []

        for gidx, group_labels in enumerate(confusion_groups):
            group_set = set(group_labels)
            train_subset, train_indices = subset_examples_with_indices(sa, group_set)
            val_subset, val_indices = subset_examples_with_indices(sb, group_set)
            if not train_subset or not val_subset:
                raise ValueError(f"Confusion group {gidx} has empty SA or SB subset")
            model_g, tok_g, info_g = train_specialist(
                name=f"Cascade2 group{gidx}",
                model_name=args.stage2_model_name,
                train_examples=train_subset,
                val_examples=val_subset,
                labels=group_labels,
                output_dir=c2_dir / f"group_{gidx}",
                args=args,
                device=device,
                augmented=False,
            )
            group_models.append(model_g)
            group_tokenizers.append(tok_g)
            group_infos.append({"labels": group_labels, **info_g})

        # Predict every SB/SC example with every group model. Local predictions are mapped globally.
        group_pred_sb = np.full((len(sb), len(confusion_groups)), -1, dtype=np.int64)
        group_pred_sc = np.full((len(sc), len(confusion_groups)), -1, dtype=np.int64)
        for gidx, (group_labels, model_g, tok_g) in enumerate(zip(confusion_groups, group_models, group_tokenizers)):
            # Dataset needs labels in group; for inference on arbitrary examples, clone examples with a dummy
            # valid group label because labels are ignored for prediction. This keeps the dataset simple.
            dummy = group_labels[0]
            sb_dummy = [Example(**{**ex.__dict__, "label": dummy}) for ex in sb]
            sc_dummy = [Example(**{**ex.__dict__, "label": dummy}) for ex in sc]
            _, pred_sb_local, _ = predict_specialist(
                model=model_g, tokenizer=tok_g, examples=sb_dummy, labels=group_labels,
                max_length=args.stage2_max_length, batch_size=args.batch_size_stage2,
                num_workers=args.num_workers, device=device, disable_progress=args.no_progress,
                description=f"Cascade2 group{gidx} SB",
            )
            _, pred_sc_local, _ = predict_specialist(
                model=model_g, tokenizer=tok_g, examples=sc_dummy, labels=group_labels,
                max_length=args.stage2_max_length, batch_size=args.batch_size_stage2,
                num_workers=args.num_workers, device=device, disable_progress=args.no_progress,
                description=f"Cascade2 group{gidx} SC",
            )
            global_ids = np.asarray([label2id[x] for x in group_labels], dtype=np.int64)
            group_pred_sb[:, gidx] = global_ids[pred_sb_local]
            group_pred_sc[:, gidx] = global_ids[pred_sc_local]

        group_idx_sb = top1_group_index(s1_sb.prediction, labels, confusion_groups)
        group_idx_sc = top1_group_index(s1_sc.prediction, labels, confusion_groups)
        eligible_sb = group_idx_sb >= 0
        eligible_sc = group_idx_sc >= 0
        selected_group_pred_sb = s1_sb.prediction.copy()
        selected_group_pred_sc = s1_sc.prediction.copy()
        for gidx in range(len(confusion_groups)):
            selected_group_pred_sb[group_idx_sb == gidx] = group_pred_sb[group_idx_sb == gidx, gidx]
            selected_group_pred_sc[group_idx_sc == gidx] = group_pred_sc[group_idx_sc == gidx, gidx]

        if args.tune_uncertainty_on_sb:
            thresholds2, _ = tune_uncertainty_thresholds(
                s1=s1_sb,
                specialist_pred=selected_group_pred_sb,
                labels=labels,
                args=args,
                eligible_mask=eligible_sb,
            )
        else:
            thresholds2 = fixed_uncertainty_tuple(args)

        c2_sb_mask = uncertainty_mask(s1_sb, *thresholds2, args.uncertainty_rule) & eligible_sb
        c2_sc_mask = uncertainty_mask(s1_sc, *thresholds2, args.uncertainty_rule) & eligible_sc
        c2_sb_final = apply_full_specialist(s1_sb, selected_group_pred_sb, c2_sb_mask)
        c2_sc_final = apply_full_specialist(s1_sc, selected_group_pred_sc, c2_sc_mask)
        c2_sb_metrics = metrics_from_predictions(s1_sb.y_true, c2_sb_final, labels)
        c2_sc_metrics = metrics_from_predictions(s1_sc.y_true, c2_sc_final, labels)
        c2_stats = intervention_stats(s1_sc.y_true, s1_sc.prediction, c2_sc_final, c2_sc_mask)
        save_predictions_csv(
            c2_dir / "predictions_sc.csv", sc, labels, s1_sc, c2_sc_final, c2_sc_mask,
            selected_group_pred_sc, group_index=group_idx_sc,
        )
        payload2 = {
            "groups": confusion_groups,
            "group_training": group_infos,
            "routing_thresholds": {
                "max_prob": thresholds2[0], "margin": thresholds2[1], "entropy": thresholds2[2],
                "rule": args.uncertainty_rule,
            },
            "SB": c2_sb_metrics,
            "SC": c2_sc_metrics,
            "SC_intervention": c2_stats,
        }
        write_json(c2_dir / "results.json", payload2)
        all_results["cascades"]["cascade2"] = payload2
        summary_rows.append(summarize_metrics("Cascade2_SC", c2_sc_metrics, c2_stats["route_rate"]))

        del group_models
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Cascade 3: learned router + logit-augmented full specialist
    # ------------------------------------------------------------------
    if 3 in args.cascades:
        c3_dir = args.output_dir / "cascade3_learned_router_logit_specialist"
        c3_dir.mkdir(parents=True, exist_ok=True)

        if args.sa_oof_stage1_npz is not None:
            train_s1_logits = load_oof_sa_logits(args.sa_oof_stage1_npz, sa, len(labels))
            print("Cascade3: using supplied out-of-fold SA Stage-1 logits.")
        else:
            train_s1_logits = s1_sa.logits
            print(
                "WARNING: Cascade3 is using Stage-1 logits computed on SA by a Stage-1 model that may "
                "have been trained on SA. This is acceptable for exploration but OOF SA logits are "
                "recommended for paper-grade evaluation (--sa-oof-stage1-npz)."
            )

        model3, tok3, train_info3 = train_specialist(
            name="Cascade3 logit specialist",
            model_name=args.stage2_model_name,
            train_examples=sa,
            val_examples=sb,
            labels=labels,
            output_dir=c3_dir / "specialist",
            args=args,
            device=device,
            augmented=True,
            train_stage1_logits=train_s1_logits,
            val_stage1_logits=s1_sb.logits,
        )
        _, c3_sb_pred, _ = predict_specialist(
            model=model3, tokenizer=tok3, examples=sb, labels=labels,
            max_length=args.stage2_max_length, batch_size=args.batch_size_stage2,
            num_workers=args.num_workers, device=device, disable_progress=args.no_progress,
            description="Cascade3 specialist SB", augmented=True, stage1_logits=s1_sb.logits,
        )
        _, c3_sc_pred, _ = predict_specialist(
            model=model3, tokenizer=tok3, examples=sc, labels=labels,
            max_length=args.stage2_max_length, batch_size=args.batch_size_stage2,
            num_workers=args.num_workers, device=device, disable_progress=args.no_progress,
            description="Cascade3 specialist SC", augmented=True, stage1_logits=s1_sc.logits,
        )

        target_sb = make_router_target(s1_sb.y_true, s1_sb.prediction, c3_sb_pred, args.router_target)
        x_sb = router_features(s1_sb)
        groups_sb = [ex.meeting_id for ex in sb]
        oof_prob = oof_router_probabilities(
            x=x_sb,
            target=target_sb,
            meeting_groups=groups_sb,
            folds=args.router_cv_folds,
            seed=args.seed,
        )
        if args.router_threshold is None:
            threshold_grid = [float(x) for x in parse_csv_floats(args.router_threshold_grid, allow_none=False)]
            router_threshold, router_oof_metrics = tune_router_threshold(
                oof_prob, s1_sb, c3_sb_pred, labels, threshold_grid, args.metric_for_best_model
            )
        else:
            router_threshold = float(args.router_threshold)
            oof_mask = oof_prob >= router_threshold
            oof_final = apply_full_specialist(s1_sb, c3_sb_pred, oof_mask)
            router_oof_metrics = metrics_from_predictions(s1_sb.y_true, oof_final, labels)

        final_router = safe_fit_router(new_router(args.seed), x_sb, target_sb)
        fallback = float(target_sb.mean())
        sc_router_prob = router_probability(final_router, router_features(s1_sc), fallback)
        c3_sc_mask = sc_router_prob >= router_threshold
        c3_sc_final = apply_full_specialist(s1_sc, c3_sc_pred, c3_sc_mask)
        c3_sc_metrics = metrics_from_predictions(s1_sc.y_true, c3_sc_final, labels)
        c3_stats = intervention_stats(s1_sc.y_true, s1_sc.prediction, c3_sc_final, c3_sc_mask)

        save_predictions_csv(
            c3_dir / "predictions_sc.csv", sc, labels, s1_sc, c3_sc_final, c3_sc_mask,
            c3_sc_pred, router_probability=sc_router_prob,
        )
        payload3 = {
            "train_info": train_info3,
            "router_target": args.router_target,
            "router_positive_rate_SB": float(target_sb.mean()),
            "router_threshold": router_threshold,
            "SB_router_OOF_cascade_metrics": router_oof_metrics,
            "SC": c3_sc_metrics,
            "SC_intervention": c3_stats,
            "used_oof_SA_logits": args.sa_oof_stage1_npz is not None,
        }
        write_json(c3_dir / "results.json", payload3)
        all_results["cascades"]["cascade3"] = payload3
        summary_rows.append(summarize_metrics("Cascade3_SC", c3_sc_metrics, c3_stats["route_rate"]))

        del model3
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Final outputs.
    write_json(args.output_dir / "all_results.json", all_results)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.output_dir / "summary_sc.csv", index=False)

    print("\n" + "=" * 88)
    print("FINAL SC SUMMARY")
    print("=" * 88)
    print(summary_df.to_string(index=False))
    print(f"\nSaved all outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
