#!/usr/bin/env python3
"""
Experiment with three cascaded dialogue-act classifiers on the MRDA / ICSI
fine-grained 50-class dialogue-act task.

Stage 1
-------
A previously fine-tuned RoBERTa sequence classifier is loaded from
--stage1-checkpoint, frozen, and NEVER updated by this script.

Cascade 1: uncertainty -> full 50-class specialist
--------------------------------------------------
    Frozen Stage 1
       |-- confident  -> Stage-1 label
       `-- uncertain  -> Stage-2 specialist trained on all MRDA train labels

Cascade 2: uncertainty + confusion group -> group specialist
-------------------------------------------------------------
    Frozen Stage 1
       |-- confident / top-1 outside groups -> Stage-1 label
       `-- uncertain and top-1 in group     -> that group's specialist

Each group specialist is trained only on training examples whose GOLD label is in
its confusion group. MRDA-specific default groups are provided, and all groups are
CLI-configurable with repeated --confusion-group arguments.

Cascade 3: learned router -> logit-augmented specialist
-------------------------------------------------------
    Frozen Stage 1
       -> learned router from Stage-1 probabilities/logits/uncertainty
       |-- keep Stage 1
       `-- route -> Stage-2 RoBERTa whose classifier receives
                    [specialist first-token representation ; frozen Stage-1 logits]

The learned router is trained on DEV only, using GroupKFold by meeting to choose
its threshold without touching TEST. It is then re-fit on all DEV and evaluated
once on TEST. By default the router target is "specialist-benefit": route only
when the specialist fixes a Stage-1 error.

MRDA protocol
-------------
train: 51 meetings -> specialist training
dev:   11 meetings -> specialist checkpoint selection + routing/router selection
test:  11 meetings -> final unseen evaluation only
excluded: Bmr013, Bmr018

The data loader and fine-grained label derivation mirror the supplied MRDA
training script: 50 labels are derived from dialogue_act_code, z/x are ignored,
leading floor-mechanism pipe segments are skipped, rt/d specific tags are ignored,
and %, %-, %-- map to Disruption. The context representation is also identical:
relative history indices + speaker IDs + the current utterance, with left-side
token truncation so the current utterance is preserved.

Important methodological note
-----------------------------
If the Stage-1 checkpoint was trained on all 51 training meetings, Stage-1 logits
computed on those same meetings are in-sample. This does not leak TEST, but it can
make Cascade-3 training features overconfident. For a paper-grade Cascade-3 result,
provide out-of-fold training-set Stage-1 logits with --train-oof-stage1-npz.
The NPZ must contain:
    ids    : array of unique IDs in the form "meeting_id::record_id"
    logits : float array [n_examples, n_labels] in the global label order

Example
-------
CUDA_VISIBLE_DEVICES=6 python experiment_mrda_roberta_cascades.py \
  --data-path data/meetings_ICSI \
  --output-dir results/roberta_cascades_mrda_context45 \
  --stage1-checkpoint results/roberta_serialized_memory_mrda_50set_512_large/context45/best_model \
  --stage2-model-name FacebookAI/roberta-base \
  --history-size 45 \
  --max-length 512 \
  --batch-size 8 \
  --epochs 5 \
  --learning-rate 2e-5 \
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


MRDA_FINE_CODE_TO_LABEL = {
    "s": "Statement",
    "qw": "Wh-Question",
    "qh": "Rhetorical Question",
    "qrr": "Or Clause After Y/N Question",
    "qr": "Or Question",
    "qo": "Open-ended Question",
    "qy": "Y/N Question",
    "g": "Tag Question",
    "aa": "Accept",
    "aap": "Partial Accept",
    "na": "Affirmative Answer",
    "ar": "Reject",
    "arp": "Partial Reject",
    "nd": "Dispreferred Answer",
    "ng": "Negative Answer",
    "b": "Backchannel",
    "bk": "Acknowledgement",
    "ba": "Assessment/Appreciation",
    "bh": "Rhetorical Question Backchannel",
    "h": "Hold",
    "fh": "Floor Holder",
    "fg": "Floor Grabber",
    "cc": "Commitment",
    "cs": "Suggestion",
    "co": "Command",
    "am": "Maybe",
    "no": "No Knowledge",
    "m": "Mimic",
    "r": "Repeat",
    "bs": "Summary",
    "f": "Follow Me",
    "br": "Repetition Request",
    "bu": "Understanding Check",
    "df": "Defending/Explanation",
    "e": "Elaboration",
    "2": "Collaborative Completion",
    "bc": "Correct Misspeaking",
    "bsc": "Self-Correct Misspeaking",
    "bd": "Downplayer",
    "by": "Sympathy",
    "fa": "Apology",
    "ft": "Thanks",
    "fw": "Welcome",
    "fe": "Exclamation",
    "t": "About-Task",
    "tc": "Topic Change",
    "j": "Joke",
    "t1": "Self Talk",
    "t3": "Third Party Talk",
    "%": "Disruption",
}
DEFAULT_LABEL_ORDER = list(MRDA_FINE_CODE_TO_LABEL.values())
FLOOR_MECHANISM_CODES = {"fg", "fh", "h"}
IGNORED_SPECIFIC_TAGS = {"rt", "d"}

# MRDA-specific starting groups. They are intentionally thematic and disjoint.
# Override any/all of them with repeated --confusion-group arguments.
DEFAULT_CONFUSION_GROUPS = [
    # Question / checking acts.
    "Wh-Question,Rhetorical Question,Or Clause After Y/N Question,Or Question,Open-ended Question,Y/N Question,Tag Question,Rhetorical Question Backchannel,Follow Me,Repetition Request,Understanding Check",
    # Acceptance / response / feedback acts.
    "Accept,Partial Accept,Affirmative Answer,Reject,Partial Reject,Dispreferred Answer,Negative Answer,Backchannel,Acknowledgement,Assessment/Appreciation,No Knowledge,Downplayer,Exclamation",
    # Floor-management and disruption acts.
    "Hold,Floor Holder,Floor Grabber,Disruption",
    # Statement-like content and discourse-management acts.
    "Statement,Commitment,Suggestion,Command,Maybe,Summary,Defending/Explanation,Elaboration,About-Task,Topic Change,Joke,Self Talk,Third Party Talk",
    # Repair / repetition / completion acts.
    "Mimic,Repeat,Collaborative Completion,Correct Misspeaking,Self-Correct Misspeaking",
]

MRDA_TRAIN_MEETINGS = (
    "Bdb001",
    "Bed002", "Bed004", "Bed005", "Bed008", "Bed009", "Bed011", "Bed013", "Bed014", "Bed015", "Bed017",
    "Bmr002", "Bmr003", "Bmr006", "Bmr007", "Bmr008", "Bmr009", "Bmr011", "Bmr012",
    "Bmr015", "Bmr016", "Bmr020", "Bmr021", "Bmr023", "Bmr025", "Bmr026", "Bmr027",
    "Bmr029", "Bmr031",
    "Bns001", "Bns002", "Bns003",
    "Bro003", "Bro005", "Bro007", "Bro010", "Bro012", "Bro013", "Bro015", "Bro016", "Bro017",
    "Bro019", "Bro022", "Bro023", "Bro025", "Bro026", "Bro028",
    "Bsr001", "Btr001", "Btr002", "Buw001",
)
MRDA_DEV_MEETINGS = (
    "Bed003", "Bed010",
    "Bmr005", "Bmr014", "Bmr019", "Bmr024", "Bmr030",
    "Bro004", "Bro011", "Bro018", "Bro024",
)
MRDA_TEST_MEETINGS = (
    "Bed006", "Bed012", "Bed016",
    "Bmr001", "Bmr010", "Bmr022", "Bmr028",
    "Bro008", "Bro014", "Bro021", "Bro027",
)
MRDA_EXCLUDED_MEETINGS = {"Bmr013", "Bmr018"}

if not (
    len(MRDA_TRAIN_MEETINGS) == 51
    and len(MRDA_DEV_MEETINGS) == 11
    and len(MRDA_TEST_MEETINGS) == 11
):
    raise RuntimeError("Internal MRDA split definition has unexpected meeting counts.")
if (
    set(MRDA_TRAIN_MEETINGS) & set(MRDA_DEV_MEETINGS)
    or set(MRDA_TRAIN_MEETINGS) & set(MRDA_TEST_MEETINGS)
    or set(MRDA_DEV_MEETINGS) & set(MRDA_TEST_MEETINGS)
):
    raise RuntimeError("Internal MRDA split definition is not disjoint.")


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
    raw_dialogue_act_code: str = ""
    fine_dialogue_act_code: str = ""

    @property
    def unique_id(self) -> str:
        return f"{self.meeting_id}::{self.record_id}"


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
        description="MRDA three-cascade experiment with a frozen fine-tuned Stage-1 RoBERTa."
    )

    p.add_argument(
        "--data-path", "--sessions-dir",
        dest="data_path",
        type=Path,
        default=Path("data/meetings_ICSI"),
        help="MRDA JSON directory or one combined JSON file. Records are grouped by meeting_id.",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--stage1-checkpoint",
        type=Path,
        required=True,
        help="Fine-tuned 50-class MRDA Stage-1 checkpoint. It is always frozen.",
    )
    p.add_argument(
        "--stage2-model-name",
        default="FacebookAI/roberta-base",
        help="Backbone/checkpoint used to initialize Stage-2 specialists.",
    )

    p.add_argument("--meeting-field", default="meeting_id")
    p.add_argument("--code-field", default="dialogue_act_code")
    p.add_argument("--text-field", default="text")
    p.add_argument("--speaker-field", default="speaker_id")
    p.add_argument("--id-field", default="id")
    p.add_argument("--start-field", default="starttime")
    p.add_argument("--end-field", default="endtime")
    p.add_argument("--classes", nargs="+", default=DEFAULT_LABEL_ORDER)
    p.add_argument("--drop-classes", nargs="*", default=[])

    p.add_argument("--history-size", type=int, default=45)
    p.add_argument(
        "--max-length", type=int, default=512,
        help="Default max token length for both Stage 1 and Stage 2.",
    )
    p.add_argument("--stage1-max-length", type=int, default=None)
    p.add_argument("--stage2-max-length", type=int, default=None)

    p.add_argument("--cascades", nargs="+", type=int, choices=[1, 2, 3], default=[1, 2, 3])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--num-workers", type=int, default=0)

    # Defaults mirror the attached MRDA RoBERTa-large context45 run.
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--batch-size-stage1", type=int, default=None)
    p.add_argument("--batch-size-stage2", type=int, default=None)
    p.add_argument("--epochs", "--epochs-stage2", dest="epochs_stage2", type=int, default=5)
    p.add_argument(
        "--learning-rate", "--learning-rate-stage2",
        dest="learning_rate_stage2", type=float, default=2e-5,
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
        "--stage2-class-weights", action=argparse.BooleanOptionalAction, default=False
    )
    p.add_argument("--no-progress", action="store_true")

    # Uncertainty routing. "none" disables that criterion in a tuning candidate.
    p.add_argument("--uncertainty-rule", choices=["any", "all"], default="any")
    p.add_argument("--max-prob-threshold", type=float, default=0.70)
    p.add_argument("--margin-threshold", type=float, default=0.15)
    p.add_argument("--entropy-threshold", type=float, default=2.00)
    p.add_argument(
        "--tune-uncertainty-on-dev",
        "--tune-uncertainty-on-sb",
        dest="tune_uncertainty_on_dev",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tune uncertainty thresholds on DEV separately for Cascade 1 and 2.",
    )
    p.add_argument("--max-prob-grid", default="none,0.40,0.50,0.60,0.70,0.80")
    p.add_argument("--margin-grid", default="none,0.03,0.05,0.10,0.15,0.20")
    p.add_argument("--entropy-grid", default="none,1.00,1.50,2.00,2.50,3.00")

    p.add_argument(
        "--confusion-group",
        action="append",
        default=None,
        help=(
            "Cascade-2 group as comma-separated labels. Repeat for multiple groups. "
            "Groups must be disjoint. If omitted, MRDA-specific defaults are used."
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
    p.add_argument(
        "--router-threshold-grid",
        default="0.05,0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90",
    )
    p.add_argument(
        "--train-oof-stage1-npz", "--sa-oof-stage1-npz",
        dest="train_oof_stage1_npz",
        type=Path,
        default=None,
        help=(
            "Optional OOF TRAIN logits NPZ with arrays 'ids' and 'logits'. "
            "IDs must be meeting_id::record_id."
        ),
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
# Data: MRDA 50-class derivation + fixed 51/11/11 meeting split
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


def _strip_mrda_annotation_suffixes(segment: str) -> str:
    segment = segment.strip()
    if ":" in segment:
        segment = segment.split(":", 1)[0]
    if "." in segment:
        segment = segment.split(".", 1)[0]
    return segment.strip()


def _mrda_general_code(segment: str) -> str:
    cleaned = _strip_mrda_annotation_suffixes(segment)
    return cleaned.split("^", 1)[0].strip() if cleaned else ""


def derive_mrda_50class_code(raw_code: str) -> Optional[str]:
    """Mirror the supplied MRDA fine-grained target derivation exactly."""
    raw_code = safe_str(raw_code)
    if not raw_code:
        return None
    segments = [part.strip() for part in raw_code.split("|") if part.strip()]
    if not segments:
        return None
    selected = segments[0]
    if len(segments) > 1 and _mrda_general_code(segments[0]) in FLOOR_MECHANISM_CODES:
        selected = segments[-1]
    cleaned = _strip_mrda_annotation_suffixes(selected)
    if not cleaned:
        return None
    parts = [part.strip() for part in cleaned.split("^") if part.strip()]
    if not parts:
        return None
    general = parts[0]
    if general.startswith("%"):
        return "%"
    if general in {"z", "x"}:
        return None
    specific_tags: List[str] = []
    for tag in parts[1:]:
        tag = tag.split("(", 1)[0].strip()
        if not tag or tag in IGNORED_SPECIFIC_TAGS:
            continue
        specific_tags.append(tag)
    if specific_tags:
        candidate = specific_tags[0]
        if candidate.startswith("%"):
            candidate = "%"
        return candidate if candidate in MRDA_FINE_CODE_TO_LABEL else None
    return general if general in MRDA_FINE_CODE_TO_LABEL else None


def derive_mrda_50class_label(raw_code: str) -> Tuple[Optional[str], Optional[str]]:
    fine_code = derive_mrda_50class_code(raw_code)
    if fine_code is None:
        return None, None
    return fine_code, MRDA_FINE_CODE_TO_LABEL[fine_code]


def build_context_input(
    history: Sequence[Tuple[str, str]], current_speaker: str, current_text: str
) -> str:
    n = len(history)
    lines = [
        f"[{idx - n}] {speaker or 'UNK'} : {utterance}"
        for idx, (speaker, utterance) in enumerate(history)
    ]
    lines.append(f'"current" {current_speaker or "UNK"} : {current_text}')
    return "\n".join(lines)


def build_meeting_examples(
    *,
    meeting_id: str,
    records: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    allowed: set[str],
) -> Tuple[List[Example], Counter[str]]:
    records = sorted(
        records,
        key=lambda r: (
            safe_float(r.get(args.start_field), 0.0),
            safe_float(r.get(args.end_field), 0.0),
            safe_str(r.get(args.id_field), ""),
        ),
    )
    history: deque[Tuple[str, str]] = deque(maxlen=args.history_size)
    examples: List[Example] = []
    ignored: Counter[str] = Counter()
    for idx, record in enumerate(records):
        raw_code = safe_str(record.get(args.code_field))
        fine_code, label = derive_mrda_50class_label(raw_code)
        text = safe_str(record.get(args.text_field))
        speaker = safe_str(record.get(args.speaker_field), "UNK") or "UNK"

        if not raw_code:
            ignored["__MISSING_DIALOGUE_ACT_CODE__"] += 1
        elif fine_code is None or label is None:
            first_segment = raw_code.split("|", 1)[0]
            general_code = _mrda_general_code(first_segment)
            if general_code == "z":
                ignored["__NONLABELED_Z__"] += 1
            elif general_code == "x":
                ignored["__NONSPEECH_X__"] += 1
            else:
                ignored[f"__UNMAPPED_CODE__:{raw_code}"] += 1
        elif label not in allowed:
            ignored[f"__DROPPED_CLASS__:{label}"] += 1
        elif not text:
            ignored["__MISSING_TEXT__"] += 1
        else:
            examples.append(
                Example(
                    record_id=safe_str(record.get(args.id_field), f"{meeting_id}_{idx}"),
                    meeting_id=meeting_id,
                    speaker_id=speaker,
                    starttime=safe_float(record.get(args.start_field), 0.0),
                    endtime=safe_float(record.get(args.end_field), 0.0),
                    text=text,
                    input_text=build_context_input(list(history), speaker, text),
                    label=label,
                    raw_dialogue_act_code=raw_code,
                    fine_dialogue_act_code=fine_code,
                )
            )
        # Exactly as in the supplied training script: every text-bearing utterance
        # can contribute history, even if it is not itself a usable target.
        if text:
            history.append((speaker, text))
    return examples, ignored


def load_splits(args: argparse.Namespace) -> Dict[str, List[Example]]:
    data_path: Path = args.data_path
    if not data_path.exists():
        raise ValueError(f"MRDA data path does not exist: {data_path}")
    if data_path.is_file():
        if data_path.suffix.lower() != ".json":
            raise ValueError(f"MRDA data file must be .json: {data_path}")
        json_files = [data_path]
    elif data_path.is_dir():
        json_files = sorted(data_path.glob("*.json"))
        if not json_files:
            raise ValueError(f"No immediate *.json files found in {data_path}")
    else:
        raise ValueError(f"MRDA data path is neither a file nor directory: {data_path}")

    records_by_meeting: Dict[str, List[Dict[str, Any]]] = {}
    malformed: Counter[str] = Counter()
    for path in prog(json_files, desc="Load MRDA JSON", disable=args.no_progress, total=len(json_files)):
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        for record in extract_records(obj, path):
            meeting_id = safe_str(record.get(args.meeting_field))
            if not meeting_id:
                malformed["__MISSING_MEETING_ID__"] += 1
                continue
            records_by_meeting.setdefault(meeting_id, []).append(record)

    expected = set(MRDA_TRAIN_MEETINGS) | set(MRDA_DEV_MEETINGS) | set(MRDA_TEST_MEETINGS)
    available = set(records_by_meeting)
    missing = sorted(expected - available)
    if missing:
        raise ValueError("Missing expected MRDA meetings: " + ", ".join(missing))
    extra = sorted(available - expected - MRDA_EXCLUDED_MEETINGS)
    if extra:
        print("NOTE: ignoring unassigned MRDA meetings: " + ", ".join(extra))
    excluded_present = sorted(available & MRDA_EXCLUDED_MEETINGS)
    if excluded_present:
        print("Excluded MRDA meetings present and ignored: " + ", ".join(excluded_present))

    requested = [str(x).strip() for x in args.classes if str(x).strip()]
    dropped = {str(x).strip() for x in args.drop_classes if str(x).strip()}
    allowed = set(x for x in requested if x not in dropped)
    if not allowed:
        raise ValueError("No MRDA classes remain after --drop-classes")

    split_map = {
        "TRAIN": MRDA_TRAIN_MEETINGS,
        "DEV": MRDA_DEV_MEETINGS,
        "TEST": MRDA_TEST_MEETINGS,
    }
    result: Dict[str, List[Example]] = {}
    ignored_total: Counter[str] = Counter(malformed)
    for split, meeting_ids in split_map.items():
        rows: List[Example] = []
        for mid in prog(meeting_ids, desc=f"Build {split}", disable=args.no_progress, total=len(meeting_ids)):
            meeting_examples, ignored = build_meeting_examples(
                meeting_id=mid, records=records_by_meeting[mid], args=args, allowed=allowed
            )
            rows.extend(meeting_examples)
            ignored_total.update(ignored)
        result[split] = rows
        print(f"{split}: {len(rows)} examples from {len(meeting_ids)} meetings")
    if ignored_total:
        print(f"Ignored record counts: {dict(sorted(ignored_total.items()))}")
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
            "raw_dialogue_act_code": ex.raw_dialogue_act_code,
            "fine_dialogue_act_code": ex.fine_dialogue_act_code,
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
    # Prefer explicit checkpoint label names; this also permits a requested subset.
    if label2id and all(label in label2id for label in labels):
        return [int(label2id[label]) for label in labels]
    if int(getattr(model.config, "num_labels", -1)) != len(labels):
        raise ValueError(
            f"Stage-1 checkpoint has num_labels={getattr(model.config, 'num_labels', None)} "
            f"but experiment requests {len(labels)} labels and checkpoint label2id could not resolve them."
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
        ids=[x.unique_id for x in examples],
        y_true=np.asarray(ys, dtype=np.int64),
        logits=np.concatenate(logits_all, axis=0),
    )


def load_oof_train_logits(path: Path, examples: Sequence[Example], n_labels: int) -> np.ndarray:
    data = np.load(path, allow_pickle=False)
    ids = [str(x) for x in data["ids"].tolist()]
    logits = np.asarray(data["logits"], dtype=np.float32)
    if logits.ndim != 2 or logits.shape[1] != n_labels:
        raise ValueError(f"OOF logits must have shape [N,{n_labels}], got {logits.shape}")
    by_id = {rid: logits[i] for i, rid in enumerate(ids)}
    missing = [ex.unique_id for ex in examples if ex.unique_id not in by_id]
    if missing:
        raise ValueError(f"OOF NPZ is missing {len(missing)} TRAIN IDs; first few: {missing[:10]}")
    return np.stack([by_id[ex.unique_id] for ex in examples], axis=0)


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
        raise ValueError("Need at least 2 distinct DEV meetings for router GroupKFold")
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

    requested_labels = [str(x).strip() for x in args.classes if str(x).strip()]
    dropped = {str(x).strip() for x in args.drop_classes if str(x).strip()}
    labels = [x for x in requested_labels if x not in dropped]
    if len(labels) != len(set(labels)):
        raise ValueError("--classes contains duplicates")
    unknown = [x for x in labels if x not in DEFAULT_LABEL_ORDER]
    if unknown:
        raise ValueError(f"Unknown MRDA fine-grained classes: {unknown}")
    if not labels:
        raise ValueError("No labels remain")
    label2id = {x: i for i, x in enumerate(labels)}

    raw_groups = args.confusion_group if args.confusion_group else DEFAULT_CONFUSION_GROUPS
    # If classes were dropped, remove them from default groups. Custom groups remain strict.
    if args.confusion_group is None:
        cleaned_groups: List[str] = []
        label_set = set(labels)
        for raw in raw_groups:
            members = [x.strip() for x in raw.split(",") if x.strip() in label_set]
            if len(members) >= 2:
                cleaned_groups.append(",".join(members))
        raw_groups = cleaned_groups
    confusion_groups = parse_confusion_groups(raw_groups, labels)

    print("=" * 88)
    print("MRDA CASCADE CONFIG")
    print("=" * 88)
    print(f"Device: {device}")
    print(f"Data path: {args.data_path}")
    print(f"Stage-1 checkpoint: {args.stage1_checkpoint}")
    print(f"Stage-2 model: {args.stage2_model_name}")
    print(f"History size: {args.history_size}")
    print(f"Stage-1 max length: {args.stage1_max_length}")
    print(f"Stage-2 max length: {args.stage2_max_length}")
    print(f"Labels: {len(labels)}")
    print(f"Cascades: {args.cascades}")
    print(f"Confusion groups: {confusion_groups}")

    config_dump = vars(args).copy()
    config_dump = {k: str(v) if isinstance(v, Path) else v for k, v in config_dump.items()}
    config_dump.update(
        {
            "dataset": "MRDA / ICSI",
            "data_partition": "MRDA fixed 51/11/11 meeting split",
            "label_scheme": "MRDA fine-grained 50-class",
            "labels": labels,
            "resolved_confusion_groups": confusion_groups,
            "train_sessions": list(MRDA_TRAIN_MEETINGS),
            "dev_sessions": list(MRDA_DEV_MEETINGS),
            "test_sessions": list(MRDA_TEST_MEETINGS),
            "excluded_meetings": sorted(MRDA_EXCLUDED_MEETINGS),
        }
    )
    write_json(args.output_dir / "cascade_config.json", config_dump)

    splits = load_splits(args)
    train, dev, test = splits["TRAIN"], splits["DEV"], splits["TEST"]

    # Frozen Stage 1.
    stage1_tokenizer = AutoTokenizer.from_pretrained(args.stage1_checkpoint, use_fast=True)
    stage1_tokenizer.truncation_side = "left"
    stage1_model = AutoModelForSequenceClassification.from_pretrained(args.stage1_checkpoint)
    for p in stage1_model.parameters():
        p.requires_grad_(False)
    stage1_model.to(device)
    stage1_model.eval()

    stage1_outputs: Dict[str, Stage1Output] = {}
    for split_name, examples in [("TRAIN", train), ("DEV", dev), ("TEST", test)]:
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

    s1_train = stage1_outputs["TRAIN"]
    s1_dev = stage1_outputs["DEV"]
    s1_test = stage1_outputs["TEST"]
    baseline_dev = metrics_from_predictions(s1_dev.y_true, s1_dev.prediction, labels)
    baseline_test = metrics_from_predictions(s1_test.y_true, s1_test.prediction, labels)
    write_json(args.output_dir / "baseline_stage1_dev.json", baseline_dev)
    write_json(args.output_dir / "baseline_stage1_test.json", baseline_test)

    summary_rows = [summarize_metrics("Stage1_baseline_TEST", baseline_test, route_rate=0.0)]
    all_results: Dict[str, Any] = {
        "baseline": {"DEV": baseline_dev, "TEST": baseline_test},
        "cascades": {},
    }

    # ------------------------------------------------------------------
    # Cascade 1: uncertainty -> full 50-class specialist
    # ------------------------------------------------------------------
    if 1 in args.cascades:
        c1_dir = args.output_dir / "cascade1_full_specialist"
        model1, tok1, train_info1 = train_specialist(
            name="Cascade1 specialist",
            model_name=args.stage2_model_name,
            train_examples=train,
            val_examples=dev,
            labels=labels,
            output_dir=c1_dir,
            args=args,
            device=device,
            augmented=False,
        )
        _, c1_dev_pred, _ = predict_specialist(
            model=model1, tokenizer=tok1, examples=dev, labels=labels,
            max_length=args.stage2_max_length, batch_size=args.batch_size_stage2,
            num_workers=args.num_workers, device=device, disable_progress=args.no_progress,
            description="Cascade1 specialist DEV",
        )
        _, c1_test_pred, _ = predict_specialist(
            model=model1, tokenizer=tok1, examples=test, labels=labels,
            max_length=args.stage2_max_length, batch_size=args.batch_size_stage2,
            num_workers=args.num_workers, device=device, disable_progress=args.no_progress,
            description="Cascade1 specialist TEST",
        )

        if args.tune_uncertainty_on_dev:
            thresholds1, _ = tune_uncertainty_thresholds(
                s1=s1_dev, specialist_pred=c1_dev_pred, labels=labels, args=args
            )
        else:
            thresholds1 = fixed_uncertainty_tuple(args)

        c1_dev_mask = uncertainty_mask(s1_dev, *thresholds1, args.uncertainty_rule)
        c1_test_mask = uncertainty_mask(s1_test, *thresholds1, args.uncertainty_rule)
        c1_dev_final = apply_full_specialist(s1_dev, c1_dev_pred, c1_dev_mask)
        c1_test_final = apply_full_specialist(s1_test, c1_test_pred, c1_test_mask)
        c1_dev_metrics = metrics_from_predictions(s1_dev.y_true, c1_dev_final, labels)
        c1_test_metrics = metrics_from_predictions(s1_test.y_true, c1_test_final, labels)
        c1_stats = intervention_stats(
            s1_test.y_true, s1_test.prediction, c1_test_final, c1_test_mask
        )
        save_predictions_csv(
            c1_dir / "predictions_test.csv", test, labels, s1_test,
            c1_test_final, c1_test_mask, c1_test_pred,
        )
        payload1 = {
            "train_info": train_info1,
            "routing_thresholds": {
                "max_prob": thresholds1[0], "margin": thresholds1[1],
                "entropy": thresholds1[2], "rule": args.uncertainty_rule,
            },
            "DEV": c1_dev_metrics,
            "TEST": c1_test_metrics,
            "TEST_intervention": c1_stats,
        }
        write_json(c1_dir / "results.json", payload1)
        all_results["cascades"]["cascade1"] = payload1
        summary_rows.append(
            summarize_metrics("Cascade1_TEST", c1_test_metrics, c1_stats["route_rate"])
        )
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
            train_subset, _ = subset_examples_with_indices(train, group_set)
            dev_subset, _ = subset_examples_with_indices(dev, group_set)
            if not train_subset or not dev_subset:
                raise ValueError(f"Confusion group {gidx} has empty TRAIN or DEV subset")
            model_g, tok_g, info_g = train_specialist(
                name=f"Cascade2 group{gidx}",
                model_name=args.stage2_model_name,
                train_examples=train_subset,
                val_examples=dev_subset,
                labels=group_labels,
                output_dir=c2_dir / f"group_{gidx}",
                args=args,
                device=device,
                augmented=False,
            )
            group_models.append(model_g)
            group_tokenizers.append(tok_g)
            group_infos.append(
                {
                    "labels": group_labels,
                    "train_examples": len(train_subset),
                    "dev_examples": len(dev_subset),
                    **info_g,
                }
            )

        # Every group model predicts all examples; only the model selected by the
        # frozen Stage-1 top-1 class can actually intervene.
        group_pred_dev = np.full((len(dev), len(confusion_groups)), -1, dtype=np.int64)
        group_pred_test = np.full((len(test), len(confusion_groups)), -1, dtype=np.int64)
        for gidx, (group_labels, model_g, tok_g) in enumerate(
            zip(confusion_groups, group_models, group_tokenizers)
        ):
            dummy = group_labels[0]
            dev_dummy = [Example(**{**ex.__dict__, "label": dummy}) for ex in dev]
            test_dummy = [Example(**{**ex.__dict__, "label": dummy}) for ex in test]
            _, pred_dev_local, _ = predict_specialist(
                model=model_g, tokenizer=tok_g, examples=dev_dummy, labels=group_labels,
                max_length=args.stage2_max_length, batch_size=args.batch_size_stage2,
                num_workers=args.num_workers, device=device, disable_progress=args.no_progress,
                description=f"Cascade2 group{gidx} DEV",
            )
            _, pred_test_local, _ = predict_specialist(
                model=model_g, tokenizer=tok_g, examples=test_dummy, labels=group_labels,
                max_length=args.stage2_max_length, batch_size=args.batch_size_stage2,
                num_workers=args.num_workers, device=device, disable_progress=args.no_progress,
                description=f"Cascade2 group{gidx} TEST",
            )
            global_ids = np.asarray([label2id[x] for x in group_labels], dtype=np.int64)
            group_pred_dev[:, gidx] = global_ids[pred_dev_local]
            group_pred_test[:, gidx] = global_ids[pred_test_local]

        group_idx_dev = top1_group_index(s1_dev.prediction, labels, confusion_groups)
        group_idx_test = top1_group_index(s1_test.prediction, labels, confusion_groups)
        eligible_dev = group_idx_dev >= 0
        eligible_test = group_idx_test >= 0
        selected_group_pred_dev = s1_dev.prediction.copy()
        selected_group_pred_test = s1_test.prediction.copy()
        for gidx in range(len(confusion_groups)):
            selected_group_pred_dev[group_idx_dev == gidx] = group_pred_dev[group_idx_dev == gidx, gidx]
            selected_group_pred_test[group_idx_test == gidx] = group_pred_test[group_idx_test == gidx, gidx]

        if args.tune_uncertainty_on_dev:
            thresholds2, _ = tune_uncertainty_thresholds(
                s1=s1_dev,
                specialist_pred=selected_group_pred_dev,
                labels=labels,
                args=args,
                eligible_mask=eligible_dev,
            )
        else:
            thresholds2 = fixed_uncertainty_tuple(args)

        c2_dev_mask = uncertainty_mask(s1_dev, *thresholds2, args.uncertainty_rule) & eligible_dev
        c2_test_mask = uncertainty_mask(s1_test, *thresholds2, args.uncertainty_rule) & eligible_test
        c2_dev_final = apply_full_specialist(s1_dev, selected_group_pred_dev, c2_dev_mask)
        c2_test_final = apply_full_specialist(s1_test, selected_group_pred_test, c2_test_mask)
        c2_dev_metrics = metrics_from_predictions(s1_dev.y_true, c2_dev_final, labels)
        c2_test_metrics = metrics_from_predictions(s1_test.y_true, c2_test_final, labels)
        c2_stats = intervention_stats(
            s1_test.y_true, s1_test.prediction, c2_test_final, c2_test_mask
        )
        save_predictions_csv(
            c2_dir / "predictions_test.csv", test, labels, s1_test,
            c2_test_final, c2_test_mask, selected_group_pred_test,
            group_index=group_idx_test,
        )
        payload2 = {
            "groups": confusion_groups,
            "group_training": group_infos,
            "routing_thresholds": {
                "max_prob": thresholds2[0], "margin": thresholds2[1],
                "entropy": thresholds2[2], "rule": args.uncertainty_rule,
            },
            "DEV": c2_dev_metrics,
            "TEST": c2_test_metrics,
            "TEST_intervention": c2_stats,
        }
        write_json(c2_dir / "results.json", payload2)
        all_results["cascades"]["cascade2"] = payload2
        summary_rows.append(
            summarize_metrics("Cascade2_TEST", c2_test_metrics, c2_stats["route_rate"])
        )
        del group_models
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Cascade 3: learned router + logit-augmented full specialist
    # ------------------------------------------------------------------
    if 3 in args.cascades:
        c3_dir = args.output_dir / "cascade3_learned_router_logit_specialist"
        c3_dir.mkdir(parents=True, exist_ok=True)

        if args.train_oof_stage1_npz is not None:
            train_s1_logits = load_oof_train_logits(
                args.train_oof_stage1_npz, train, len(labels)
            )
            print("Cascade3: using supplied out-of-fold TRAIN Stage-1 logits.")
        else:
            train_s1_logits = s1_train.logits
            print(
                "WARNING: Cascade3 is using Stage-1 logits computed on TRAIN by a Stage-1 model "
                "that was likely trained on TRAIN. This is fine for exploration, but OOF TRAIN "
                "logits are recommended for paper-grade evaluation (--train-oof-stage1-npz)."
            )

        model3, tok3, train_info3 = train_specialist(
            name="Cascade3 logit specialist",
            model_name=args.stage2_model_name,
            train_examples=train,
            val_examples=dev,
            labels=labels,
            output_dir=c3_dir / "specialist",
            args=args,
            device=device,
            augmented=True,
            train_stage1_logits=train_s1_logits,
            val_stage1_logits=s1_dev.logits,
        )
        _, c3_dev_pred, _ = predict_specialist(
            model=model3, tokenizer=tok3, examples=dev, labels=labels,
            max_length=args.stage2_max_length, batch_size=args.batch_size_stage2,
            num_workers=args.num_workers, device=device, disable_progress=args.no_progress,
            description="Cascade3 specialist DEV", augmented=True,
            stage1_logits=s1_dev.logits,
        )
        _, c3_test_pred, _ = predict_specialist(
            model=model3, tokenizer=tok3, examples=test, labels=labels,
            max_length=args.stage2_max_length, batch_size=args.batch_size_stage2,
            num_workers=args.num_workers, device=device, disable_progress=args.no_progress,
            description="Cascade3 specialist TEST", augmented=True,
            stage1_logits=s1_test.logits,
        )

        target_dev = make_router_target(
            s1_dev.y_true, s1_dev.prediction, c3_dev_pred, args.router_target
        )
        x_dev = router_features(s1_dev)
        groups_dev = [ex.meeting_id for ex in dev]
        oof_prob = oof_router_probabilities(
            x=x_dev,
            target=target_dev,
            meeting_groups=groups_dev,
            folds=args.router_cv_folds,
            seed=args.seed,
        )
        if args.router_threshold is None:
            threshold_grid = [
                float(x) for x in parse_csv_floats(args.router_threshold_grid, allow_none=False)
            ]
            router_threshold, router_oof_metrics = tune_router_threshold(
                oof_prob, s1_dev, c3_dev_pred, labels,
                threshold_grid, args.metric_for_best_model,
            )
        else:
            router_threshold = float(args.router_threshold)
            oof_mask = oof_prob >= router_threshold
            oof_final = apply_full_specialist(s1_dev, c3_dev_pred, oof_mask)
            router_oof_metrics = metrics_from_predictions(
                s1_dev.y_true, oof_final, labels
            )

        final_router = safe_fit_router(new_router(args.seed), x_dev, target_dev)
        fallback = float(target_dev.mean())
        test_router_prob = router_probability(
            final_router, router_features(s1_test), fallback
        )
        c3_test_mask = test_router_prob >= router_threshold
        c3_test_final = apply_full_specialist(s1_test, c3_test_pred, c3_test_mask)
        c3_test_metrics = metrics_from_predictions(
            s1_test.y_true, c3_test_final, labels
        )
        c3_stats = intervention_stats(
            s1_test.y_true, s1_test.prediction, c3_test_final, c3_test_mask
        )
        save_predictions_csv(
            c3_dir / "predictions_test.csv", test, labels, s1_test,
            c3_test_final, c3_test_mask, c3_test_pred,
            router_probability=test_router_prob,
        )
        payload3 = {
            "train_info": train_info3,
            "router_target": args.router_target,
            "router_positive_rate_DEV": float(target_dev.mean()),
            "router_threshold": router_threshold,
            "DEV_router_OOF_cascade_metrics": router_oof_metrics,
            "TEST": c3_test_metrics,
            "TEST_intervention": c3_stats,
            "used_oof_TRAIN_logits": args.train_oof_stage1_npz is not None,
        }
        write_json(c3_dir / "results.json", payload3)
        all_results["cascades"]["cascade3"] = payload3
        summary_rows.append(
            summarize_metrics("Cascade3_TEST", c3_test_metrics, c3_stats["route_rate"])
        )
        del model3
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_json(args.output_dir / "all_results.json", all_results)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.output_dir / "summary_test.csv", index=False)

    print("\n" + "=" * 88)
    print("FINAL MRDA TEST SUMMARY")
    print("=" * 88)
    print(summary_df.to_string(index=False))
    print(f"\nSaved all outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
