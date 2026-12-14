#!/usr/bin/env python3
"""
Capability-specialized multi-agent experiment for fine-grained MRDA dialogue-act
recognition.

This script is intentionally separate from experiment_mrda_roberta_cascades.py.
It reuses that script's exact MRDA label mapping, fixed 51/11/11 split, context
serialization, metrics, and frozen Stage-1 inference so that results remain
directly comparable.

Architecture
============
1) Frozen generalist
   A previously fine-tuned 50-class RoBERTa-large Stage-1 model.

2) Shared task-adapted encoder
   A previously MRDA-fine-tuned RoBERTa-base encoder (recommended:
   context25 / max_length256). It is frozen and cached once.

3) Capability agents
   CF agent:
       shared embedding -> lightweight adapter -> DA head
                                        -> 3-way Communicative Function head
       CF targets are derived from MRDA DA tags using the Forward/Backward/Other
       mapping reported by Qamar et al. (ACL 2025).

   TM agent:
       shared embedding + causal speaker/turn features -> lightweight adapter
                                                    -> DA head
                                                    -> 3-way Turn Management head
       TM supervision follows the MRDA rule used by Qamar et al.:
       continuation if previous speaker is the same; otherwise Backchannel and
       Disruption are no-floor, Floor Grabber depends on whether the speaker
       continues, and other turns are new-floor.
       IMPORTANT: next-speaker identity is used only to create the training
       target. It is never given to the model as an input feature.

   DS agent:
       shared current embedding attends over previous utterance embeddings from
       the same meeting. The attention scores are trained with MRDA adjacency-pair
       supervision and the resulting retrieved context predicts the DA.
       Only preceding turns are visible at inference.

4) Utility router / soft mixture
   The three agents are trained on TRAIN only for a fixed number of epochs.
   Their DEV predictions and the frozen Stage-1 DEV predictions are therefore
   out-of-training predictions for all base components.

   A small router is then trained on DEV as a stacking/meta-learning stage.
   The router has an explicit "keep generalist" option and three expert options.
   It is trained with:
       - fused dialogue-act NLL,
       - auxiliary utility-target supervision, and
       - a routing-cost penalty encouraging the no-agent path.

   TEST is used only once after the router is fixed.

Why this protocol
=================
The previous confusion-set cascades showed that local specialists can correct
Stage-1 mistakes but also destroy correct predictions. This experiment tests a
different hypothesis: agents should model complementary prerequisites of DA
understanding (communicative function, turn management, dialogue structure)
and contribute evidence through a learned mixture rather than replacing the
generalist solely because its confidence crossed a threshold.

Ablations written by this script
================================
- Stage1_generalist
- CF_agent_standalone
- TM_agent_standalone
- DS_agent_standalone
- Stage1_plus_CF_fixed
- Stage1_plus_TM_fixed
- Stage1_plus_DS_fixed
- Capability_router_soft
- Capability_router_hard
- Oracle_any_agent (diagnostic upper bound; never a deployable system)

Recommended first run
=====================
CUDA_VISIBLE_DEVICES=6 python experiment_mrda_capability_agents.py \
  --data-path data/meetings_ICSI \
  --output-dir results/mrda_capability_agents_seed42 \
  --stage1-checkpoint results/roberta_serialized_memory_mrda_50set_512_large/context45/best_model \
  --shared-encoder-checkpoint results/<MRDA_ROBERTA_BASE_CONTEXT25_MAX256>/best_model \
  --stage1-history-size 45 \
  --stage1-max-length 512 \
  --agent-history-size 25 \
  --agent-max-length 256 \
  --agent-epochs 8 \
  --router-epochs 20 \
  --seed 42

Dependencies
============
python -m pip install torch transformers numpy pandas scikit-learn tqdm

The file experiment_mrda_roberta_cascades.py must be importable from the same
directory (or PYTHONPATH), because this experiment deliberately reuses its
validated MRDA loader conventions, label mapping, split constants, metrics, and
Stage-1 inference.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

try:
    import experiment_mrda_roberta_cascades as base
except ImportError as exc:
    raise ImportError(
        "experiment_mrda_capability_agents.py must be placed next to "
        "experiment_mrda_roberta_cascades.py (or that module must be on PYTHONPATH)."
    ) from exc


# -----------------------------------------------------------------------------
# Communicative-function mapping
# -----------------------------------------------------------------------------

CF_LABELS = ("Backward", "Forward", "Other")
CF2ID = {x: i for i, x in enumerate(CF_LABELS)}

# Table-12 style MRDA -> SWBD-DAMSL dimension mapping used in the ACL-2025
# dialogue-understanding analysis. Only labels present in this 50-class setup
# are included here.
CF_FORWARD = {
    "Statement",
    "Topic Change",
    "Y/N Question",
    "Wh-Question",
    "Or Question",
    "Or Clause After Y/N Question",
    "Open-ended Question",
    "Rhetorical Question",
    "Command",
    "Suggestion",
    "Commitment",
    "Follow Me",
    "Exclamation",
    "Apology",
    "Thanks",
    "Welcome",
    "Tag Question",
}

CF_BACKWARD = {
    "Backchannel",
    "Acknowledgement",
    "Assessment/Appreciation",
    "Rhetorical Question Backchannel",
    "Accept",
    "Partial Accept",
    "Affirmative Answer",
    "Reject",
    "Partial Reject",
    "Dispreferred Answer",
    "Negative Answer",
    "Maybe",
    "No Knowledge",
    "Repetition Request",
    "Understanding Check",
    "Repeat",
    "Mimic",
    "Summary",
    "Correct Misspeaking",
    "Self-Correct Misspeaking",
    "Defending/Explanation",
    "Elaboration",
    "Collaborative Completion",
    "Downplayer",
    "Sympathy",
}

CF_OTHER = {
    "Self Talk",
    "Third Party Talk",
    "Disruption",
    "About-Task",
    "Hold",
    "Floor Grabber",
    "Floor Holder",
    "Joke",
}

TM_LABELS = ("No Floor", "Floor Continuation", "New Floor")
TM2ID = {x: i for i, x in enumerate(TM_LABELS)}


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Node:
    global_index: int
    meeting_id: str
    record_id: str
    speaker_id: str
    starttime: float
    endtime: float
    text: str
    agent_input_text: str
    adjacency_raw: str
    adjacency_ids: Tuple[str, ...]


@dataclass(frozen=True)
class AgentExample:
    # These attributes intentionally match base.Example where relevant so the
    # validated base.run_stage1() can consume this object directly.
    record_id: str
    meeting_id: str
    speaker_id: str
    starttime: float
    endtime: float
    text: str
    input_text: str                 # Stage-1 serialized context
    agent_input_text: str           # shared-agent serialized context
    label: str
    raw_dialogue_act_code: str
    fine_dialogue_act_code: str
    node_index: int
    meeting_node_position: int
    adjacency_ids: Tuple[str, ...]
    cf_target: int
    tm_target: int
    turn_features: Tuple[float, ...]

    @property
    def unique_id(self) -> str:
        return f"{self.meeting_id}::{self.record_id}"


@dataclass
class SplitBundle:
    examples: List[AgentExample]
    nodes: List[Node]
    meeting_to_node_indices: Dict[str, List[int]]


def prog(iterable: Iterable[Any], *, desc: str, disable: bool, total: Optional[int] = None):
    if tqdm is None or disable:
        return iterable
    return tqdm(iterable, desc=desc, total=total)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(value: str) -> torch.device:
    if value == "cpu":
        return torch.device("cpu")
    if value == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cf_target_from_label(label: str) -> int:
    if label in CF_BACKWARD:
        return CF2ID["Backward"]
    if label in CF_FORWARD:
        return CF2ID["Forward"]
    if label in CF_OTHER:
        return CF2ID["Other"]
    raise KeyError(f"No CF mapping for MRDA label {label!r}")


_ADJ_RE = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)[_\-]?([abAB])")


def parse_adjacency_ids(value: Any) -> Tuple[str, ...]:
    """Extract local adjacency-pair roots such as 12 from noisy MRDA AP strings.

    Examples handled:
      1a -> ("1",)
      1b++++.2a -> ("1","2")
      12b/13a -> ("12","13")
      34_a -> ("34",)

    A small number of malformed/non-AP strings remain intentionally unmapped.
    They are reported in the output diagnostics rather than guessed.
    """
    raw = base.safe_str(value).strip()
    if not raw:
        return ()
    roots = []
    for number, _side in _ADJ_RE.findall(raw):
        roots.append(number)
    return tuple(sorted(set(roots)))


def _speaker_turn_features(
    prior_nodes: Sequence[Node],
    current_speaker: str,
    starttime: float,
    endtime: float,
) -> Tuple[float, ...]:
    """Causal speaker/turn features. No next-speaker information is used."""
    speaker = current_speaker or "UNK"
    duration = max(0.0, endtime - starttime)

    if not prior_nodes:
        return (
            0.0,  # same previous
            0.0,  # log turns since self
            0.0,  # log seconds since self
            0.0,  # same-speaker run length
            0.0,  # switches last 5
            0.0,  # unique speakers last 5
            0.0,  # self share last 5
            0.0,  # self share last 10
            0.0,  # signed prev-gap squash
            math.log1p(duration),
        )

    prev = prior_nodes[-1]
    same_prev = float(prev.speaker_id == speaker)

    last_self_pos = None
    last_self_end = None
    for j in range(len(prior_nodes) - 1, -1, -1):
        if prior_nodes[j].speaker_id == speaker:
            last_self_pos = j
            last_self_end = prior_nodes[j].endtime
            break

    if last_self_pos is None:
        turns_since_self = float(len(prior_nodes) + 1)
        seconds_since_self = max(0.0, starttime - prior_nodes[0].starttime)
    else:
        turns_since_self = float(len(prior_nodes) - last_self_pos)
        seconds_since_self = max(0.0, starttime - float(last_self_end))

    run = 0
    for node in reversed(prior_nodes):
        if node.speaker_id == speaker:
            run += 1
        else:
            break

    last5 = list(prior_nodes[-5:])
    last10 = list(prior_nodes[-10:])
    switches = 0
    for a, b in zip(last5[:-1], last5[1:]):
        switches += int(a.speaker_id != b.speaker_id)

    unique5 = len({x.speaker_id for x in last5})
    share5 = sum(x.speaker_id == speaker for x in last5) / max(1, len(last5))
    share10 = sum(x.speaker_id == speaker for x in last10) / max(1, len(last10))

    prev_gap = starttime - prev.endtime
    # Signed log compression preserves overlap (<0) vs pause (>0).
    prev_gap_scaled = math.copysign(math.log1p(abs(prev_gap)), prev_gap)

    return (
        same_prev,
        math.log1p(turns_since_self),
        math.log1p(seconds_since_self),
        min(float(run), 10.0) / 10.0,
        switches / 4.0,
        unique5 / 5.0,
        share5,
        share10,
        prev_gap_scaled,
        math.log1p(duration),
    )


def _tm_target(
    *,
    label: str,
    current_speaker: str,
    previous_speaker: Optional[str],
    next_speaker: Optional[str],
) -> int:
    """Gold auxiliary TM target following the MRDA floor-status rule.

    next_speaker is used ONLY to construct the training/evaluation target for
    Floor Grabber. It is never part of model input features.
    """
    if previous_speaker is not None and previous_speaker == current_speaker:
        return TM2ID["Floor Continuation"]
    if label == "Backchannel":
        return TM2ID["No Floor"]
    if label == "Floor Grabber":
        if next_speaker is not None and next_speaker == current_speaker:
            return TM2ID["New Floor"]
        return TM2ID["No Floor"]
    if label == "Disruption":
        return TM2ID["No Floor"]
    return TM2ID["New Floor"]


def _records_for_data_path(data_path: Path, args: argparse.Namespace) -> Dict[str, List[Dict[str, Any]]]:
    if not data_path.exists():
        raise ValueError(f"MRDA data path does not exist: {data_path}")
    if data_path.is_file():
        if data_path.suffix.lower() != ".json":
            raise ValueError("This script expects an extracted MRDA JSON directory or one JSON file.")
        paths = [data_path]
    else:
        paths = sorted(data_path.glob("*.json"))
        if not paths:
            raise ValueError(f"No immediate *.json files found in {data_path}")

    by_meeting: Dict[str, List[Dict[str, Any]]] = {}
    for path in prog(paths, desc="Load MRDA JSON", disable=args.no_progress, total=len(paths)):
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        for rec in base.extract_records(obj, path):
            mid = base.safe_str(rec.get(args.meeting_field))
            if mid:
                by_meeting.setdefault(mid, []).append(rec)
    return by_meeting


def build_meeting_bundle(
    meeting_id: str,
    records: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    labels: Sequence[str],
    global_node_offset: int,
) -> Tuple[List[AgentExample], List[Node]]:
    allowed = set(labels)
    records = sorted(
        records,
        key=lambda r: (
            base.safe_float(r.get(args.start_field), 0.0),
            base.safe_float(r.get(args.end_field), 0.0),
            base.safe_str(r.get(args.id_field), ""),
        ),
    )

    # First identify all text-bearing turns and pre-compute both context views.
    stage1_hist: deque[Tuple[str, str]] = deque(maxlen=args.stage1_history_size)
    agent_hist: deque[Tuple[str, str]] = deque(maxlen=args.agent_history_size)
    provisional: List[Tuple[Dict[str, Any], Node, str, str, Optional[str], Optional[str]]] = []

    for idx, rec in enumerate(records):
        text = base.safe_str(rec.get(args.text_field))
        if not text:
            continue
        speaker = base.safe_str(rec.get(args.speaker_field), "UNK") or "UNK"
        rid = base.safe_str(rec.get(args.id_field), f"{meeting_id}_{idx}")
        start = base.safe_float(rec.get(args.start_field), 0.0)
        end = base.safe_float(rec.get(args.end_field), 0.0)
        raw_code = base.safe_str(rec.get(args.code_field))
        fine_code, label = base.derive_mrda_50class_label(raw_code)

        stage1_text = base.build_context_input(list(stage1_hist), speaker, text)
        agent_text = base.build_context_input(list(agent_hist), speaker, text)
        node = Node(
            global_index=global_node_offset + len(provisional),
            meeting_id=meeting_id,
            record_id=rid,
            speaker_id=speaker,
            starttime=start,
            endtime=end,
            text=text,
            agent_input_text=agent_text,
            adjacency_raw=base.safe_str(rec.get(args.adjacency_field)),
            adjacency_ids=parse_adjacency_ids(rec.get(args.adjacency_field)),
        )
        provisional.append((rec, node, stage1_text, raw_code, fine_code, label))
        stage1_hist.append((speaker, text))
        agent_hist.append((speaker, text))

    nodes = [x[1] for x in provisional]
    examples: List[AgentExample] = []
    for pos, (rec, node, stage1_text, raw_code, fine_code, label) in enumerate(provisional):
        if fine_code is None or label is None or label not in allowed:
            continue
        prev_speaker = nodes[pos - 1].speaker_id if pos > 0 else None
        next_speaker = nodes[pos + 1].speaker_id if pos + 1 < len(nodes) else None
        turn_features = _speaker_turn_features(
            nodes[:pos], node.speaker_id, node.starttime, node.endtime
        )
        examples.append(
            AgentExample(
                record_id=node.record_id,
                meeting_id=meeting_id,
                speaker_id=node.speaker_id,
                starttime=node.starttime,
                endtime=node.endtime,
                text=node.text,
                input_text=stage1_text,
                agent_input_text=node.agent_input_text,
                label=label,
                raw_dialogue_act_code=raw_code,
                fine_dialogue_act_code=fine_code or "",
                node_index=node.global_index,
                meeting_node_position=pos,
                adjacency_ids=node.adjacency_ids,
                cf_target=cf_target_from_label(label),
                tm_target=_tm_target(
                    label=label,
                    current_speaker=node.speaker_id,
                    previous_speaker=prev_speaker,
                    next_speaker=next_speaker,
                ),
                turn_features=turn_features,
            )
        )
    return examples, nodes


def load_all_splits(args: argparse.Namespace, labels: Sequence[str]) -> Dict[str, SplitBundle]:
    records_by_meeting = _records_for_data_path(args.data_path, args)
    expected = set(base.MRDA_TRAIN_MEETINGS) | set(base.MRDA_DEV_MEETINGS) | set(base.MRDA_TEST_MEETINGS)
    missing = sorted(expected - set(records_by_meeting))
    if missing:
        raise ValueError("Missing fixed MRDA meetings: " + ", ".join(missing))

    bundles: Dict[str, SplitBundle] = {}
    global_offset = 0
    for split_name, meeting_ids in (
        ("train", base.MRDA_TRAIN_MEETINGS),
        ("dev", base.MRDA_DEV_MEETINGS),
        ("test", base.MRDA_TEST_MEETINGS),
    ):
        examples: List[AgentExample] = []
        nodes: List[Node] = []
        meeting_to_node_indices: Dict[str, List[int]] = {}
        for mid in meeting_ids:
            exs, nds = build_meeting_bundle(
                mid, records_by_meeting[mid], args, labels, global_offset
            )
            meeting_to_node_indices[mid] = [n.global_index for n in nds]
            examples.extend(exs)
            nodes.extend(nds)
            global_offset += len(nds)
        bundles[split_name] = SplitBundle(
            examples=examples,
            nodes=nodes,
            meeting_to_node_indices=meeting_to_node_indices,
        )

    expected_counts = {"train": 75393, "dev": 15435, "test": 15163}
    for split_name, expected_count in expected_counts.items():
        got = len(bundles[split_name].examples)
        if got != expected_count:
            print(
                f"WARNING: {split_name} has {got} usable examples; the established "
                f"50-class setup had {expected_count}. Check preprocessing if this is unexpected."
            )
    return bundles


# -----------------------------------------------------------------------------
# Shared frozen encoder cache
# -----------------------------------------------------------------------------

def _cache_key(args: argparse.Namespace) -> str:
    raw = json.dumps(
        {
            "checkpoint": str(args.shared_encoder_checkpoint),
            "history": args.agent_history_size,
            "max_length": args.agent_max_length,
            "text_mode": args.agent_text_mode,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def node_text(node: Node, mode: str) -> str:
    if mode == "current":
        return f'"current" {node.speaker_id or "UNK"} : {node.text}'
    return node.agent_input_text


@torch.no_grad()
def encode_nodes(
    nodes: Sequence[Node],
    args: argparse.Namespace,
    device: torch.device,
) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(args.shared_encoder_checkpoint, use_fast=True)
    tokenizer.truncation_side = "left"
    model = AutoModel.from_pretrained(args.shared_encoder_checkpoint)
    model.to(device)
    model.eval()

    all_vecs: List[np.ndarray] = []
    bs = args.embedding_batch_size
    for start in prog(
        range(0, len(nodes), bs),
        desc="Cache shared MRDA encoder",
        disable=args.no_progress,
        total=math.ceil(len(nodes) / bs),
    ):
        chunk = nodes[start : start + bs]
        enc = tokenizer(
            [node_text(n, args.agent_text_mode) for n in chunk],
            truncation=True,
            max_length=args.agent_max_length,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc).last_hidden_state[:, 0, :]
        all_vecs.append(out.detach().cpu().float().numpy())

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(all_vecs, axis=0).astype(np.float32)


def build_or_load_embedding_cache(
    bundles: Mapping[str, SplitBundle],
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    all_nodes = bundles["train"].nodes + bundles["dev"].nodes + bundles["test"].nodes
    # global_index values must map exactly into concatenated node order.
    for i, node in enumerate(all_nodes):
        if node.global_index != i:
            raise AssertionError(
                f"Node global-index mismatch at row {i}: {node.global_index}"
            )

    cache_dir = args.embedding_cache_dir or (args.output_dir / "embedding_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(args)
    npy_path = cache_dir / f"mrda_shared_embeddings_{key}.npy"
    meta_path = cache_dir / f"mrda_shared_embeddings_{key}.json"

    meta = {
        "checkpoint": str(args.shared_encoder_checkpoint),
        "agent_history_size": args.agent_history_size,
        "agent_max_length": args.agent_max_length,
        "agent_text_mode": args.agent_text_mode,
        "n_nodes": len(all_nodes),
        "ids_sha1": hashlib.sha1(
            "\n".join(f"{n.meeting_id}::{n.record_id}" for n in all_nodes).encode("utf-8")
        ).hexdigest(),
    }

    if npy_path.exists() and meta_path.exists() and not args.rebuild_embedding_cache:
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old == meta:
            print(f"Loading shared embedding cache: {npy_path}")
            arr = np.load(npy_path, mmap_mode=None).astype(np.float32)
            if arr.shape[0] != len(all_nodes):
                raise ValueError("Embedding cache row count mismatch.")
            return arr, meta
        print("Embedding cache metadata mismatch; rebuilding cache.")

    arr = encode_nodes(all_nodes, args, device)
    np.save(npy_path, arr.astype(np.float16))
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return arr, meta


# -----------------------------------------------------------------------------
# Fixed arrays for lightweight agents
# -----------------------------------------------------------------------------

@dataclass
class PreparedSplit:
    examples: List[AgentExample]
    current_embeddings: np.ndarray
    y: np.ndarray
    cf_y: np.ndarray
    tm_y: np.ndarray
    turn_features: np.ndarray
    hist_indices: np.ndarray
    hist_mask: np.ndarray
    hist_same_speaker: np.ndarray
    hist_log_distance: np.ndarray
    hist_link_target: np.ndarray


def fit_turn_scaler(train_examples: Sequence[AgentExample]) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray([e.turn_features for e in train_examples], dtype=np.float32)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


def prepare_split(
    bundle: SplitBundle,
    all_node_embeddings: np.ndarray,
    label2id: Mapping[str, int],
    turn_mean: np.ndarray,
    turn_std: np.ndarray,
    history_size: int,
) -> PreparedSplit:
    n = len(bundle.examples)
    y = np.asarray([label2id[e.label] for e in bundle.examples], dtype=np.int64)
    cf_y = np.asarray([e.cf_target for e in bundle.examples], dtype=np.int64)
    tm_y = np.asarray([e.tm_target for e in bundle.examples], dtype=np.int64)
    turn = np.asarray([e.turn_features for e in bundle.examples], dtype=np.float32)
    turn = (turn - turn_mean) / turn_std
    cur = np.stack([all_node_embeddings[e.node_index] for e in bundle.examples], axis=0)

    hist_indices = np.full((n, history_size), -1, dtype=np.int64)
    hist_mask = np.zeros((n, history_size), dtype=np.float32)
    same_spk = np.zeros((n, history_size), dtype=np.float32)
    log_dist = np.zeros((n, history_size), dtype=np.float32)
    link_target = np.zeros((n, history_size), dtype=np.float32)

    node_by_global = {node.global_index: node for node in bundle.nodes}
    meeting_nodes = {
        mid: [node_by_global[idx] for idx in idxs]
        for mid, idxs in bundle.meeting_to_node_indices.items()
    }

    for row, ex in enumerate(bundle.examples):
        nodes = meeting_nodes[ex.meeting_id]
        pos = ex.meeting_node_position
        prior = nodes[max(0, pos - history_size):pos]
        offset = history_size - len(prior)
        current_ap = set(ex.adjacency_ids)
        for j, node in enumerate(prior):
            col = offset + j
            hist_indices[row, col] = node.global_index
            hist_mask[row, col] = 1.0
            same_spk[row, col] = float(node.speaker_id == ex.speaker_id)
            distance = pos - (max(0, pos - history_size) + j)
            log_dist[row, col] = math.log1p(float(distance))
            if current_ap and current_ap.intersection(node.adjacency_ids):
                link_target[row, col] = 1.0

    return PreparedSplit(
        examples=list(bundle.examples),
        current_embeddings=cur.astype(np.float32),
        y=y,
        cf_y=cf_y,
        tm_y=tm_y,
        turn_features=turn.astype(np.float32),
        hist_indices=hist_indices,
        hist_mask=hist_mask,
        hist_same_speaker=same_spk,
        hist_log_distance=log_dist,
        hist_link_target=link_target,
    )


class AgentDataset(Dataset):
    def __init__(self, prepared: PreparedSplit):
        self.p = prepared

    def __len__(self) -> int:
        return len(self.p.y)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return {
            "index": torch.tensor(i, dtype=torch.long),
            "h": torch.tensor(self.p.current_embeddings[i], dtype=torch.float32),
            "y": torch.tensor(self.p.y[i], dtype=torch.long),
            "cf_y": torch.tensor(self.p.cf_y[i], dtype=torch.long),
            "tm_y": torch.tensor(self.p.tm_y[i], dtype=torch.long),
            "turn": torch.tensor(self.p.turn_features[i], dtype=torch.float32),
            "hist_idx": torch.tensor(self.p.hist_indices[i], dtype=torch.long),
            "hist_mask": torch.tensor(self.p.hist_mask[i], dtype=torch.float32),
            "hist_same": torch.tensor(self.p.hist_same_speaker[i], dtype=torch.float32),
            "hist_dist": torch.tensor(self.p.hist_log_distance[i], dtype=torch.float32),
            "hist_link": torch.tensor(self.p.hist_link_target[i], dtype=torch.float32),
        }


# -----------------------------------------------------------------------------
# Capability agents
# -----------------------------------------------------------------------------

class Bottleneck(nn.Module):
    def __init__(self, in_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CFAgent(nn.Module):
    def __init__(self, embed_dim: int, n_da: int, hidden: int, dropout: float):
        super().__init__()
        self.adapter = Bottleneck(embed_dim, hidden, dropout)
        self.da_head = nn.Linear(hidden, n_da)
        self.cf_head = nn.Linear(hidden, len(CF_LABELS))

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.adapter(h)
        return self.da_head(z), self.cf_head(z)


class TMAgent(nn.Module):
    def __init__(
        self, embed_dim: int, turn_dim: int, n_da: int, hidden: int, dropout: float
    ):
        super().__init__()
        self.adapter = Bottleneck(embed_dim + turn_dim, hidden, dropout)
        self.da_head = nn.Linear(hidden, n_da)
        self.tm_head = nn.Linear(hidden, len(TM_LABELS))

    def forward(
        self, h: torch.Tensor, turn: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.adapter(torch.cat([h, turn], dim=-1))
        return self.da_head(z), self.tm_head(z)


class DSAgent(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        n_da: int,
        hidden: int,
        attention_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.q = nn.Linear(embed_dim, attention_dim)
        self.k = nn.Linear(embed_dim, attention_dim)
        self.rel_bias = nn.Sequential(
            nn.Linear(2, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )
        self.adapter = Bottleneck(embed_dim * 2, hidden, dropout)
        self.da_head = nn.Linear(hidden, n_da)
        self.scale = math.sqrt(max(1, attention_dim))

    def forward(
        self,
        h: torch.Tensor,
        hist_h: torch.Tensor,
        hist_mask: torch.Tensor,
        hist_same: torch.Tensor,
        hist_dist: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # h: [B,H], hist_h: [B,K,H]
        q = self.q(h).unsqueeze(1)
        k = self.k(hist_h)
        score = (q * k).sum(dim=-1) / self.scale
        rel = torch.stack([hist_same, hist_dist], dim=-1)
        score = score + self.rel_bias(rel).squeeze(-1)

        valid = hist_mask > 0
        masked_score = score.masked_fill(~valid, -1e4)
        attn = torch.softmax(masked_score, dim=-1)
        attn = attn * hist_mask
        denom = attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        attn = attn / denom
        # first-turn / no-history rows should contribute zero context.
        has_history = (hist_mask.sum(dim=-1, keepdim=True) > 0).float()
        context = torch.sum(attn.unsqueeze(-1) * hist_h, dim=1) * has_history

        z = self.adapter(torch.cat([h, context], dim=-1))
        da_logits = self.da_head(z)
        return da_logits, score


def class_weights(y: np.ndarray, n_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    total = counts.sum()
    w = np.zeros(n_classes, dtype=np.float32)
    for i, c in enumerate(counts):
        w[i] = 0.0 if c <= 0 else float(total / (n_classes * c))
    # Avoid pathological weights on ultra-rare MRDA labels.
    w = np.clip(w, 0.0, 10.0)
    return torch.tensor(w, dtype=torch.float32, device=device)


def gather_history_embeddings(
    batch: Mapping[str, torch.Tensor],
    all_embeddings_t: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    idx = batch["hist_idx"].to(device)
    safe_idx = idx.clamp_min(0)
    hist = all_embeddings_t[safe_idx]
    mask = batch["hist_mask"].to(device).unsqueeze(-1)
    return hist * mask


def make_loader(
    prepared: PreparedSplit,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        AgentDataset(prepared),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def train_capability_agent(
    kind: str,
    model: nn.Module,
    train: PreparedSplit,
    all_embeddings_t: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    n_da: int,
) -> Dict[str, Any]:
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.agent_learning_rate, weight_decay=args.agent_weight_decay
    )
    da_w = class_weights(train.y, n_da, device) if args.agent_class_weights else None
    loader = make_loader(train, args.agent_batch_size, True, args.num_workers)
    history: List[Dict[str, float]] = []

    for epoch in range(1, args.agent_epochs + 1):
        total = 0.0
        da_total = 0.0
        aux_total = 0.0
        seen = 0

        for batch in prog(
            loader,
            desc=f"Train {kind} e{epoch}",
            disable=args.no_progress,
            total=len(loader),
        ):
            h = batch["h"].to(device)
            y = batch["y"].to(device)
            opt.zero_grad(set_to_none=True)

            if kind == "cf":
                da_logits, aux_logits = model(h)
                aux_y = batch["cf_y"].to(device)
                aux_loss = F.cross_entropy(aux_logits, aux_y)
            elif kind == "tm":
                turn = batch["turn"].to(device)
                da_logits, aux_logits = model(h, turn)
                aux_y = batch["tm_y"].to(device)
                aux_loss = F.cross_entropy(aux_logits, aux_y)
            elif kind == "ds":
                hist_h = gather_history_embeddings(batch, all_embeddings_t, device)
                mask = batch["hist_mask"].to(device)
                same = batch["hist_same"].to(device)
                dist = batch["hist_dist"].to(device)
                target = batch["hist_link"].to(device)
                da_logits, link_logits = model(h, hist_h, mask, same, dist)

                # Multi-label adjacency link supervision over available causal history.
                valid = mask > 0
                if valid.any():
                    pos = target[valid].sum()
                    neg = valid.sum().float() - pos
                    pos_weight = (neg / pos.clamp_min(1.0)).clamp(1.0, 20.0)
                    link_loss_raw = F.binary_cross_entropy_with_logits(
                        link_logits[valid],
                        target[valid],
                        pos_weight=pos_weight,
                        reduction="mean",
                    )
                    aux_loss = link_loss_raw
                else:
                    aux_loss = da_logits.sum() * 0.0
            else:
                raise ValueError(kind)

            da_loss = F.cross_entropy(da_logits, y, weight=da_w)
            loss = da_loss + args.aux_loss_weight * aux_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            opt.step()

            b = y.shape[0]
            seen += b
            total += float(loss.detach()) * b
            da_total += float(da_loss.detach()) * b
            aux_total += float(aux_loss.detach()) * b

        row = {
            "epoch": epoch,
            "loss": total / max(1, seen),
            "da_loss": da_total / max(1, seen),
            "aux_loss": aux_total / max(1, seen),
        }
        history.append(row)
        print(
            f"{kind.upper()} epoch {epoch}: "
            f"loss={row['loss']:.4f} da={row['da_loss']:.4f} aux={row['aux_loss']:.4f}"
        )
    return {"history": history}


@torch.no_grad()
def predict_capability_agent(
    kind: str,
    model: nn.Module,
    prepared: PreparedSplit,
    all_embeddings_t: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    loader = make_loader(prepared, args.agent_batch_size, False, args.num_workers)
    logits_list: List[np.ndarray] = []
    aux_logits_list: List[np.ndarray] = []
    link_records: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for batch in prog(
        loader, desc=f"Predict {kind}", disable=args.no_progress, total=len(loader)
    ):
        h = batch["h"].to(device)
        if kind == "cf":
            da_logits, aux_logits = model(h)
            aux_logits_list.append(aux_logits.cpu().numpy())
        elif kind == "tm":
            da_logits, aux_logits = model(h, batch["turn"].to(device))
            aux_logits_list.append(aux_logits.cpu().numpy())
        elif kind == "ds":
            hist_h = gather_history_embeddings(batch, all_embeddings_t, device)
            mask = batch["hist_mask"].to(device)
            same = batch["hist_same"].to(device)
            dist = batch["hist_dist"].to(device)
            da_logits, link_logits = model(h, hist_h, mask, same, dist)
            link_records.append(
                (
                    link_logits.cpu().numpy(),
                    batch["hist_link"].numpy(),
                    batch["hist_mask"].numpy(),
                )
            )
        else:
            raise ValueError(kind)
        logits_list.append(da_logits.cpu().numpy())

    out: Dict[str, Any] = {"logits": np.concatenate(logits_list, axis=0)}
    if aux_logits_list:
        out["aux_logits"] = np.concatenate(aux_logits_list, axis=0)
    if link_records:
        out["link_logits"] = np.concatenate([x[0] for x in link_records], axis=0)
        out["link_target"] = np.concatenate([x[1] for x in link_records], axis=0)
        out["link_mask"] = np.concatenate([x[2] for x in link_records], axis=0)
    return out


def softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def aux_metrics(
    kind: str,
    prediction: Mapping[str, Any],
    prepared: PreparedSplit,
) -> Dict[str, Any]:
    if kind in {"cf", "tm"}:
        logits = prediction["aux_logits"]
        pred = logits.argmax(axis=1)
        truth = prepared.cf_y if kind == "cf" else prepared.tm_y
        names = CF_LABELS if kind == "cf" else TM_LABELS
        return {
            "accuracy": float(np.mean(pred == truth)),
            "macro_f1": float(
                f1_score(
                    truth,
                    pred,
                    labels=list(range(len(names))),
                    average="macro",
                    zero_division=0,
                )
            ),
            "labels": list(names),
        }

    score = prediction["link_logits"]
    target = prediction["link_target"]
    mask = prediction["link_mask"] > 0
    has_positive = (target * mask).sum(axis=1) > 0
    valid_rows = mask.sum(axis=1) > 0

    recall1 = []
    for i in np.where(has_positive)[0]:
        valid_cols = np.where(mask[i])[0]
        best_col = valid_cols[np.argmax(score[i, valid_cols])]
        recall1.append(float(target[i, best_col] > 0))

    pred_bin = (score > 0) & mask
    gold_bin = (target > 0) & mask
    tp = int(np.logical_and(pred_bin, gold_bin).sum())
    fp = int(np.logical_and(pred_bin, np.logical_not(gold_bin)).sum())
    fn = int(np.logical_and(np.logical_not(pred_bin), gold_bin).sum())
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * p * r / max(1e-12, p + r)
    return {
        "history_rows": int(valid_rows.sum()),
        "rows_with_positive_link": int(has_positive.sum()),
        "positive_link_row_rate": float(has_positive.mean()),
        "link_precision": float(p),
        "link_recall": float(r),
        "link_f1": float(f1),
        "recall_at_1_on_linked_rows": float(np.mean(recall1) if recall1 else 0.0),
    }


# -----------------------------------------------------------------------------
# Utility router
# -----------------------------------------------------------------------------

def entropy_np(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-12, 1.0)
    return -(q * np.log(q)).sum(axis=1)


def confidence_features(p: np.ndarray) -> np.ndarray:
    sorted_p = np.sort(p, axis=1)
    maxp = sorted_p[:, -1]
    margin = sorted_p[:, -1] - sorted_p[:, -2]
    ent = entropy_np(p)
    return np.stack([maxp, margin, ent], axis=1).astype(np.float32)


def router_features(
    generalist_probs: np.ndarray,
    agent_probs: Sequence[np.ndarray],
    turn_features: np.ndarray,
    shared_embeddings: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Features used to decide which capability agent should be trusted.

    stage1:
        Only frozen-generalist probabilities/uncertainty plus causal turn features.
        This is the cheapest genuinely pre-agent router.

    stage1_shared:
        Adds the already-cached shared RoBERTa-base representation. The router can
        still decide before running CF/TM/DS heads, so hard routing is selective.

    post:
        Also includes each agent's probabilities/disagreement. This is a stronger
        late-fusion control but it is not compute-selective because all agents must
        already have run.
    """
    feats: List[np.ndarray] = [
        generalist_probs.astype(np.float32),
        confidence_features(generalist_probs),
        turn_features.astype(np.float32),
    ]
    if mode in {"stage1_shared", "post"}:
        feats.append(shared_embeddings.astype(np.float32))
    if mode == "post":
        gpred = generalist_probs.argmax(axis=1)
        for p in agent_probs:
            feats.append((p - generalist_probs).astype(np.float32))
            feats.append(confidence_features(p))
            apred = p.argmax(axis=1)
            feats.append((apred == gpred).astype(np.float32)[:, None])
            kl = np.sum(
                np.clip(generalist_probs, 1e-8, 1.0)
                * (
                    np.log(np.clip(generalist_probs, 1e-8, 1.0))
                    - np.log(np.clip(p, 1e-8, 1.0))
                ),
                axis=1,
            )
            feats.append(kl.astype(np.float32)[:, None])
    return np.concatenate(feats, axis=1)


def utility_targets(
    y: np.ndarray,
    generalist_probs: np.ndarray,
    agent_probs: Sequence[np.ndarray],
) -> np.ndarray:
    """0=keep generalist, 1..E=agent.

    The target is deliberately conservative:
    - if Stage 1 is correct, keep it;
    - if Stage 1 is wrong and one or more agents are correct, choose the correct
      agent with highest probability on the gold DA;
    - otherwise keep Stage 1.
    """
    gpred = generalist_probs.argmax(axis=1)
    apreds = [p.argmax(axis=1) for p in agent_probs]
    out = np.zeros(len(y), dtype=np.int64)
    for i in range(len(y)):
        if gpred[i] == y[i]:
            continue
        correct = [j for j, pred in enumerate(apreds) if pred[i] == y[i]]
        if not correct:
            continue
        best = max(correct, key=lambda j: float(agent_probs[j][i, y[i]]))
        out[i] = best + 1
    return out


class RouterDataset(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        utility_y: np.ndarray,
        probs_stack: np.ndarray,
    ):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.utility_y = torch.tensor(utility_y, dtype=torch.long)
        self.probs_stack = torch.tensor(probs_stack, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return {
            "x": self.x[i],
            "y": self.y[i],
            "utility_y": self.utility_y[i],
            "probs_stack": self.probs_stack[i],
        }


class UtilityRouter(nn.Module):
    def __init__(self, in_dim: int, n_choices: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_choices),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def router_class_weights(target: np.ndarray, n_choices: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(target, minlength=n_choices).astype(np.float64)
    total = counts.sum()
    weights = np.ones(n_choices, dtype=np.float32)
    for i, c in enumerate(counts):
        if c > 0:
            weights[i] = min(8.0, float(total / (n_choices * c)))
    # Keep-generalist should not be down-weighted below 1: routing must earn its use.
    weights[0] = max(1.0, weights[0])
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_router(
    x_dev: np.ndarray,
    y_dev: np.ndarray,
    generalist_probs_dev: np.ndarray,
    agent_probs_dev: Sequence[np.ndarray],
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[UtilityRouter, Dict[str, Any]]:
    utility_y = utility_targets(y_dev, generalist_probs_dev, agent_probs_dev)
    probs_stack = np.stack([generalist_probs_dev, *agent_probs_dev], axis=1)

    ds = RouterDataset(x_dev, y_dev, utility_y, probs_stack)
    loader = DataLoader(
        ds,
        batch_size=args.router_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = UtilityRouter(
        x_dev.shape[1], probs_stack.shape[1], args.router_hidden_dim, args.router_dropout
    ).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.router_learning_rate, weight_decay=args.router_weight_decay
    )
    util_w = router_class_weights(utility_y, probs_stack.shape[1], device)

    history = []
    for epoch in range(1, args.router_epochs + 1):
        model.train()
        total = fused_total = util_total = route_total = 0.0
        seen = 0
        for batch in prog(
            loader,
            desc=f"Train router e{epoch}",
            disable=args.no_progress,
            total=len(loader),
        ):
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            util_y = batch["utility_y"].to(device)
            pstack = batch["probs_stack"].to(device)

            opt.zero_grad(set_to_none=True)
            gate_logits = model(x)
            gates = torch.softmax(gate_logits, dim=-1)
            mixture = (gates.unsqueeze(-1) * pstack).sum(dim=1).clamp_min(1e-8)

            fused_loss = F.nll_loss(torch.log(mixture), y)
            util_loss = F.cross_entropy(gate_logits, util_y, weight=util_w)
            route_cost = (1.0 - gates[:, 0]).mean()
            loss = (
                fused_loss
                + args.router_utility_loss_weight * util_loss
                + args.router_route_cost * route_cost
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            opt.step()

            b = y.shape[0]
            seen += b
            total += float(loss.detach()) * b
            fused_total += float(fused_loss.detach()) * b
            util_total += float(util_loss.detach()) * b
            route_total += float(route_cost.detach()) * b

        row = {
            "epoch": epoch,
            "loss": total / max(1, seen),
            "fused_nll": fused_total / max(1, seen),
            "utility_ce": util_total / max(1, seen),
            "route_cost": route_total / max(1, seen),
        }
        history.append(row)
        print(
            f"Router epoch {epoch}: loss={row['loss']:.4f} "
            f"fused={row['fused_nll']:.4f} utility={row['utility_ce']:.4f} "
            f"route={row['route_cost']:.4f}"
        )

    counts = Counter(int(x) for x in utility_y.tolist())
    return model, {
        "history": history,
        "utility_target_counts": {
            "generalist": counts.get(0, 0),
            "cf": counts.get(1, 0),
            "tm": counts.get(2, 0),
            "ds": counts.get(3, 0),
        },
        "utility_target_route_rate": float(np.mean(utility_y != 0)),
    }


@torch.no_grad()
def route_predictions(
    model: UtilityRouter,
    x: np.ndarray,
    generalist_probs: np.ndarray,
    agent_probs: Sequence[np.ndarray],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    xt = torch.tensor(x, dtype=torch.float32, device=device)
    gates_list = []
    for start in range(0, len(x), args.router_batch_size):
        gates = torch.softmax(model(xt[start : start + args.router_batch_size]), dim=-1)
        gates_list.append(gates.cpu().numpy())
    gates = np.concatenate(gates_list, axis=0)
    stack = np.stack([generalist_probs, *agent_probs], axis=1)
    soft_probs = np.sum(gates[:, :, None] * stack, axis=1)
    soft_pred = soft_probs.argmax(axis=1)

    # Hard selective residual path: choose at most one agent. The chosen agent is
    # blended with Stage 1 rather than blindly replacing it.
    expert_gate = gates[:, 1:]
    best_agent = expert_gate.argmax(axis=1)
    best_gate = expert_gate[np.arange(len(gates)), best_agent]
    route = (best_gate >= args.hard_route_threshold) & (best_gate > gates[:, 0])
    hard_probs = generalist_probs.copy()
    alpha = float(args.hard_blend_alpha)
    for j in range(len(agent_probs)):
        m = route & (best_agent == j)
        hard_probs[m] = (
            (1.0 - alpha) * generalist_probs[m] + alpha * agent_probs[j][m]
        )
    hard_pred = hard_probs.argmax(axis=1)

    return {
        "gates": gates,
        "soft_probs": soft_probs,
        "soft_pred": soft_pred,
        "hard_probs": hard_probs,
        "hard_pred": hard_pred,
        "hard_route": route,
        "hard_agent": best_agent,
        "soft_effective_route_rate": float(np.mean(1.0 - gates[:, 0] >= 0.5)),
        "hard_route_rate": float(route.mean()),
        "mean_gates": {
            "generalist": float(gates[:, 0].mean()),
            "cf": float(gates[:, 1].mean()),
            "tm": float(gates[:, 2].mean()),
            "ds": float(gates[:, 3].mean()),
        },
    }


# -----------------------------------------------------------------------------
# Evaluation helpers
# -----------------------------------------------------------------------------

def metric_bundle(y: np.ndarray, pred: np.ndarray, labels: Sequence[str]) -> Dict[str, Any]:
    return base.metrics_from_predictions(y, pred, labels)


def intervention_stats(
    y: np.ndarray,
    stage1_pred: np.ndarray,
    final_pred: np.ndarray,
    routed: np.ndarray,
) -> Dict[str, Any]:
    routed = np.asarray(routed, dtype=bool)
    wr = int(np.sum(routed & (stage1_pred != y) & (final_pred == y)))
    rw = int(np.sum(routed & (stage1_pred == y) & (final_pred != y)))
    return {
        "routed": int(routed.sum()),
        "route_rate": float(routed.mean()),
        "wrong_to_right": wr,
        "right_to_wrong": rw,
        "net_corrections": wr - rw,
        "beneficial_intervention_rate": float(wr / max(1, int(routed.sum()))),
    }


def fixed_residual(
    generalist_probs: np.ndarray,
    agent_probs: np.ndarray,
    alpha: float,
) -> np.ndarray:
    p = (1.0 - alpha) * generalist_probs + alpha * agent_probs
    return p / p.sum(axis=1, keepdims=True)


def oracle_prediction(
    y: np.ndarray,
    generalist_probs: np.ndarray,
    agent_probs: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    gpred = generalist_probs.argmax(axis=1)
    out = gpred.copy()
    routed = np.zeros(len(y), dtype=bool)
    apreds = [p.argmax(axis=1) for p in agent_probs]
    for i in range(len(y)):
        if gpred[i] == y[i]:
            continue
        choices = [j for j, pred in enumerate(apreds) if pred[i] == y[i]]
        if choices:
            j = max(choices, key=lambda k: float(agent_probs[k][i, y[i]]))
            out[i] = apreds[j][i]
            routed[i] = True
    return out, routed


def write_summary_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    cols = ["system", "accuracy", "macro_f1", "weighted_f1", "route_rate"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in cols})


def write_prediction_csv(
    path: Path,
    examples: Sequence[AgentExample],
    labels: Sequence[str],
    y: np.ndarray,
    stage1_pred: np.ndarray,
    cf_pred: np.ndarray,
    tm_pred: np.ndarray,
    ds_pred: np.ndarray,
    router: Mapping[str, Any],
) -> None:
    gates = router["gates"]
    hard_pred = router["hard_pred"]
    soft_pred = router["soft_pred"]
    hard_route = router["hard_route"]
    hard_agent = router["hard_agent"]
    names = np.asarray(["CF", "TM", "DS"])
    rows = []
    for i, ex in enumerate(examples):
        rows.append(
            {
                "unique_id": ex.unique_id,
                "meeting_id": ex.meeting_id,
                "record_id": ex.record_id,
                "speaker_id": ex.speaker_id,
                "gold": labels[int(y[i])],
                "stage1": labels[int(stage1_pred[i])],
                "cf_agent": labels[int(cf_pred[i])],
                "tm_agent": labels[int(tm_pred[i])],
                "ds_agent": labels[int(ds_pred[i])],
                "router_soft": labels[int(soft_pred[i])],
                "router_hard": labels[int(hard_pred[i])],
                "hard_routed": bool(hard_route[i]),
                "hard_agent": str(names[int(hard_agent[i])]) if hard_route[i] else "generalist",
                "gate_generalist": float(gates[i, 0]),
                "gate_cf": float(gates[i, 1]),
                "gate_tm": float(gates[i, 2]),
                "gate_ds": float(gates[i, 3]),
                "text": ex.text,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="MRDA capability-specialized multi-agent DA experiment."
    )
    p.add_argument("--data-path", type=Path, default=Path("data/meetings_ICSI"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--stage1-checkpoint", type=Path, required=True)
    p.add_argument(
        "--shared-encoder-checkpoint",
        required=True,
        help=(
            "MRDA-finetuned RoBERTa-base checkpoint used only as a frozen shared "
            "encoder for the CF/TM/DS agents. Recommended: context25/max_length256."
        ),
    )

    p.add_argument("--meeting-field", default="meeting_id")
    p.add_argument("--code-field", default="dialogue_act_code")
    p.add_argument("--text-field", default="text")
    p.add_argument("--speaker-field", default="speaker_id")
    p.add_argument("--id-field", default="id")
    p.add_argument("--start-field", default="starttime")
    p.add_argument("--end-field", default="endtime")
    p.add_argument("--adjacency-field", default="adjacency")

    p.add_argument("--stage1-history-size", type=int, default=45)
    p.add_argument("--stage1-max-length", type=int, default=512)
    p.add_argument("--agent-history-size", type=int, default=25)
    p.add_argument("--agent-max-length", type=int, default=256)
    p.add_argument(
        "--agent-text-mode",
        choices=["serialized", "current"],
        default="serialized",
        help=(
            "Input used to cache shared RoBERTa-base embeddings. 'serialized' should "
            "match a context-trained checkpoint; 'current' is a representation ablation."
        ),
    )
    p.add_argument("--ds-history-size", type=int, default=25)

    p.add_argument("--batch-size-stage1", type=int, default=8)
    p.add_argument("--embedding-batch-size", type=int, default=32)
    p.add_argument("--agent-batch-size", type=int, default=256)
    p.add_argument("--router-batch-size", type=int, default=512)

    p.add_argument("--agent-hidden-dim", type=int, default=256)
    p.add_argument("--ds-attention-dim", type=int, default=128)
    p.add_argument("--agent-dropout", type=float, default=0.15)
    p.add_argument("--agent-epochs", type=int, default=8)
    p.add_argument("--agent-learning-rate", type=float, default=3e-4)
    p.add_argument("--agent-weight-decay", type=float, default=0.01)
    p.add_argument("--agent-class-weights", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--aux-loss-weight", type=float, default=0.5)

    p.add_argument(
        "--router-feature-mode",
        choices=["stage1", "stage1_shared", "post"],
        default="stage1_shared",
        help=(
            "Features available to the utility router. 'stage1' uses only Stage-1 "
            "outputs plus causal turn features; 'stage1_shared' additionally uses the "
            "shared frozen RoBERTa-base embedding and remains pre-agent/selective; "
            "'post' also consumes agent outputs and is a late-fusion control."
        ),
    )
    p.add_argument("--router-hidden-dim", type=int, default=192)
    p.add_argument("--router-dropout", type=float, default=0.20)
    p.add_argument("--router-epochs", type=int, default=20)
    p.add_argument("--router-learning-rate", type=float, default=2e-4)
    p.add_argument("--router-weight-decay", type=float, default=0.01)
    p.add_argument("--router-utility-loss-weight", type=float, default=0.5)
    p.add_argument(
        "--router-route-cost",
        type=float,
        default=0.03,
        help="Penalty on 1 - generalist_gate. Larger values make routing more conservative.",
    )

    p.add_argument(
        "--fixed-agent-blend-alpha",
        type=float,
        default=0.25,
        help="Fixed residual weight used only for single-agent ablations.",
    )
    p.add_argument("--hard-route-threshold", type=float, default=0.50)
    p.add_argument("--hard-blend-alpha", type=float, default=0.50)

    p.add_argument("--gradient-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--embedding-cache-dir", type=Path, default=None)
    p.add_argument("--rebuild-embedding-cache", action="store_true")
    p.add_argument("--save-models", action=argparse.BooleanOptionalAction, default=True)
    return p


def parse_args() -> argparse.Namespace:
    args = build_parser().parse_args()
    if args.stage1_history_size < 0 or args.agent_history_size < 0:
        raise ValueError("History sizes must be non-negative.")
    if args.stage1_max_length <= 0 or args.agent_max_length <= 0:
        raise ValueError("Max lengths must be positive.")
    if args.ds_history_size <= 0:
        raise ValueError("--ds-history-size must be positive.")
    return args


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    labels = list(base.DEFAULT_LABEL_ORDER)
    label2id = {x: i for i, x in enumerate(labels)}

    # Sanity-check that every label has exactly one CF mapping.
    mapped = CF_FORWARD | CF_BACKWARD | CF_OTHER
    missing_cf = [x for x in labels if x not in mapped]
    overlaps = (
        (CF_FORWARD & CF_BACKWARD)
        | (CF_FORWARD & CF_OTHER)
        | (CF_BACKWARD & CF_OTHER)
    )
    if missing_cf or overlaps:
        raise RuntimeError(
            f"CF mapping invalid. missing={missing_cf}, overlaps={sorted(overlaps)}"
        )

    print(f"Device: {device}")
    print("Loading fixed MRDA 51/11/11 split with capability metadata...")
    bundles = load_all_splits(args, labels)
    print(
        "Examples: "
        + ", ".join(f"{k}={len(v.examples)}" for k, v in bundles.items())
    )
    print(
        "Text-bearing nodes: "
        + ", ".join(f"{k}={len(v.nodes)}" for k, v in bundles.items())
    )

    # Diagnostics for adjacency parsing.
    train_nodes = bundles["train"].nodes
    ap_nonempty = sum(bool(n.adjacency_raw) for n in train_nodes)
    ap_parsed = sum(bool(n.adjacency_ids) for n in train_nodes)
    print(
        f"TRAIN adjacency: raw_nonempty={ap_nonempty}, parsed={ap_parsed}, "
        f"coverage={ap_parsed / max(1, ap_nonempty):.3f}"
    )

    # Frozen Stage-1 generalist: DEV and TEST only. This preserves TEST as unseen
    # and makes DEV a clean stacking/meta-training set for the router.
    stage1_tokenizer = AutoTokenizer.from_pretrained(args.stage1_checkpoint, use_fast=True)
    stage1_tokenizer.truncation_side = "left"
    stage1_model = AutoModelForSequenceClassification.from_pretrained(args.stage1_checkpoint)
    stage1_model.to(device)
    for p in stage1_model.parameters():
        p.requires_grad = False
    stage1_model.eval()

    s1_dev = base.run_stage1(
        stage1_model,
        stage1_tokenizer,
        bundles["dev"].examples,
        labels,
        args.stage1_max_length,
        args.batch_size_stage1,
        args.num_workers,
        device,
        args.no_progress,
        "Stage1 DEV",
    )
    s1_test = base.run_stage1(
        stage1_model,
        stage1_tokenizer,
        bundles["test"].examples,
        labels,
        args.stage1_max_length,
        args.batch_size_stage1,
        args.num_workers,
        device,
        args.no_progress,
        "Stage1 TEST",
    )
    del stage1_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Shared task-adapted RoBERTa-base embedding cache.
    all_emb, cache_meta = build_or_load_embedding_cache(bundles, args, device)
    embed_dim = int(all_emb.shape[1])
    all_embeddings_t = torch.tensor(all_emb, dtype=torch.float32, device=device)

    turn_mean, turn_std = fit_turn_scaler(bundles["train"].examples)
    prepared = {
        split: prepare_split(
            bundles[split],
            all_emb,
            label2id,
            turn_mean,
            turn_std,
            args.ds_history_size,
        )
        for split in ("train", "dev", "test")
    }

    # Train capability agents on TRAIN only. Fixed epochs: DEV is not used for
    # expert checkpoint selection, leaving it clean for the utility router.
    cf_model = CFAgent(
        embed_dim, len(labels), args.agent_hidden_dim, args.agent_dropout
    )
    tm_model = TMAgent(
        embed_dim,
        prepared["train"].turn_features.shape[1],
        len(labels),
        args.agent_hidden_dim,
        args.agent_dropout,
    )
    ds_model = DSAgent(
        embed_dim,
        len(labels),
        args.agent_hidden_dim,
        args.ds_attention_dim,
        args.agent_dropout,
    )

    training_logs = {}
    training_logs["cf"] = train_capability_agent(
        "cf", cf_model, prepared["train"], all_embeddings_t, args, device, len(labels)
    )
    training_logs["tm"] = train_capability_agent(
        "tm", tm_model, prepared["train"], all_embeddings_t, args, device, len(labels)
    )
    training_logs["ds"] = train_capability_agent(
        "ds", ds_model, prepared["train"], all_embeddings_t, args, device, len(labels)
    )

    if args.save_models:
        torch.save(cf_model.state_dict(), args.output_dir / "cf_agent.pt")
        torch.save(tm_model.state_dict(), args.output_dir / "tm_agent.pt")
        torch.save(ds_model.state_dict(), args.output_dir / "ds_agent.pt")

    # Predict agents on DEV/TEST.
    agent_pred: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for split in ("dev", "test"):
        agent_pred[split] = {
            "cf": predict_capability_agent(
                "cf", cf_model, prepared[split], all_embeddings_t, args, device
            ),
            "tm": predict_capability_agent(
                "tm", tm_model, prepared[split], all_embeddings_t, args, device
            ),
            "ds": predict_capability_agent(
                "ds", ds_model, prepared[split], all_embeddings_t, args, device
            ),
        }

    # Free expert modules only after prediction if needed; router consumes saved probs.
    cf_probs_dev = softmax_np(agent_pred["dev"]["cf"]["logits"])
    tm_probs_dev = softmax_np(agent_pred["dev"]["tm"]["logits"])
    ds_probs_dev = softmax_np(agent_pred["dev"]["ds"]["logits"])
    cf_probs_test = softmax_np(agent_pred["test"]["cf"]["logits"])
    tm_probs_test = softmax_np(agent_pred["test"]["tm"]["logits"])
    ds_probs_test = softmax_np(agent_pred["test"]["ds"]["logits"])

    # Standalone/auxiliary diagnostics.
    diagnostics = {
        "embedding_cache": cache_meta,
        "adjacency_parse": {
            "train_raw_nonempty": ap_nonempty,
            "train_parsed_nonempty": ap_parsed,
            "parse_coverage": float(ap_parsed / max(1, ap_nonempty)),
        },
        "auxiliary": {
            split: {
                kind: aux_metrics(kind, agent_pred[split][kind], prepared[split])
                for kind in ("cf", "tm", "ds")
            }
            for split in ("dev", "test")
        },
        "training": training_logs,
    }

    # Utility router trained on DEV only from out-of-training predictions.
    x_dev = router_features(
        s1_dev.probabilities,
        [cf_probs_dev, tm_probs_dev, ds_probs_dev],
        prepared["dev"].turn_features,
        prepared["dev"].current_embeddings,
        args.router_feature_mode,
    )
    x_test = router_features(
        s1_test.probabilities,
        [cf_probs_test, tm_probs_test, ds_probs_test],
        prepared["test"].turn_features,
        prepared["test"].current_embeddings,
        args.router_feature_mode,
    )
    router, router_train_log = train_router(
        x_dev,
        prepared["dev"].y,
        s1_dev.probabilities,
        [cf_probs_dev, tm_probs_dev, ds_probs_dev],
        args,
        device,
    )
    if args.save_models:
        torch.save(router.state_dict(), args.output_dir / "utility_router.pt")

    router_dev = route_predictions(
        router,
        x_dev,
        s1_dev.probabilities,
        [cf_probs_dev, tm_probs_dev, ds_probs_dev],
        args,
        device,
    )
    router_test = route_predictions(
        router,
        x_test,
        s1_test.probabilities,
        [cf_probs_test, tm_probs_test, ds_probs_test],
        args,
        device,
    )

    # Evaluation.
    results: Dict[str, Any] = {"DEV": {}, "TEST": {}}
    summary_rows: List[Dict[str, Any]] = []

    for split, s1, r, cf_p, tm_p, ds_p in (
        ("DEV", s1_dev, router_dev, cf_probs_dev, tm_probs_dev, ds_probs_dev),
        ("TEST", s1_test, router_test, cf_probs_test, tm_probs_test, ds_probs_test),
    ):
        y = s1.y_true
        gpred = s1.prediction
        agent_ps = [cf_p, tm_p, ds_p]
        agent_names = ["CF", "TM", "DS"]

        m = metric_bundle(y, gpred, labels)
        results[split]["Stage1_generalist"] = m
        if split == "TEST":
            summary_rows.append(base.summarize_metrics("Stage1_generalist_TEST", m, 0.0))

        for name, p in zip(agent_names, agent_ps):
            pred = p.argmax(axis=1)
            mm = metric_bundle(y, pred, labels)
            results[split][f"{name}_agent_standalone"] = mm
            if split == "TEST":
                summary_rows.append(
                    base.summarize_metrics(f"{name}_agent_standalone_TEST", mm, 1.0)
                )

            blend = fixed_residual(s1.probabilities, p, args.fixed_agent_blend_alpha)
            bpred = blend.argmax(axis=1)
            bm = metric_bundle(y, bpred, labels)
            routed = bpred != gpred
            results[split][f"Stage1_plus_{name}_fixed"] = {
                **bm,
                "intervention": intervention_stats(y, gpred, bpred, routed),
            }
            if split == "TEST":
                summary_rows.append(
                    base.summarize_metrics(
                        f"Stage1_plus_{name}_fixed_TEST", bm, float(routed.mean())
                    )
                )

        soft_pred = r["soft_pred"]
        soft_m = metric_bundle(y, soft_pred, labels)
        soft_route = (1.0 - r["gates"][:, 0]) >= 0.5
        results[split]["Capability_router_soft"] = {
            **soft_m,
            "mean_gates": r["mean_gates"],
            "effective_route_rate": r["soft_effective_route_rate"],
            "intervention": intervention_stats(y, gpred, soft_pred, soft_route),
        }
        if split == "TEST":
            summary_rows.append(
                base.summarize_metrics(
                    "Capability_router_soft_TEST",
                    soft_m,
                    r["soft_effective_route_rate"],
                )
            )

        hard_pred = r["hard_pred"]
        hard_m = metric_bundle(y, hard_pred, labels)
        results[split]["Capability_router_hard"] = {
            **hard_m,
            "mean_gates": r["mean_gates"],
            "intervention": intervention_stats(y, gpred, hard_pred, r["hard_route"]),
        }
        if split == "TEST":
            summary_rows.append(
                base.summarize_metrics(
                    "Capability_router_hard_TEST", hard_m, r["hard_route_rate"]
                )
            )

        oracle_pred, oracle_route = oracle_prediction(y, s1.probabilities, agent_ps)
        oracle_m = metric_bundle(y, oracle_pred, labels)
        results[split]["Oracle_any_agent"] = {
            **oracle_m,
            "intervention": intervention_stats(y, gpred, oracle_pred, oracle_route),
            "diagnostic_only": True,
        }
        if split == "TEST":
            summary_rows.append(
                base.summarize_metrics(
                    "Oracle_any_agent_TEST", oracle_m, float(oracle_route.mean())
                )
            )

    diagnostics["router"] = {
        "training": router_train_log,
        "DEV_mean_gates": router_dev["mean_gates"],
        "TEST_mean_gates": router_test["mean_gates"],
        "hard_route_threshold": args.hard_route_threshold,
        "hard_blend_alpha": args.hard_blend_alpha,
        "feature_mode": args.router_feature_mode,
        "feature_dim": int(x_dev.shape[1]),
        "hard_routing_is_pre_agent_selective": args.router_feature_mode in {"stage1", "stage1_shared"},
    }

    # Output.
    config = vars(args).copy()
    for key, value in list(config.items()):
        if isinstance(value, Path):
            config[key] = str(value)

    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (args.output_dir / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    (args.output_dir / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    write_summary_csv(args.output_dir / "summary.csv", summary_rows)

    write_prediction_csv(
        args.output_dir / "test_predictions.csv",
        bundles["test"].examples,
        labels,
        prepared["test"].y,
        s1_test.prediction,
        cf_probs_test.argmax(axis=1),
        tm_probs_test.argmax(axis=1),
        ds_probs_test.argmax(axis=1),
        router_test,
    )

    # Compact console summary.
    print("\nTEST summary")
    print("system,accuracy,macro_f1,weighted_f1,route_rate")
    for row in summary_rows:
        print(
            f"{row['system']},"
            f"{row['accuracy']:.10f},"
            f"{row['macro_f1']:.10f},"
            f"{row['weighted_f1']:.10f},"
            f"{row.get('route_rate', 0.0):.10f}"
        )

    print(f"\nSaved results to: {args.output_dir}")


if __name__ == "__main__":
    main()
