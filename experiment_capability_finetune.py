#!/usr/bin/env python3
"""Equal-strength capability agents: full fine-tuning with a capability auxiliary loss.

Motivation
----------
The earlier TM/DS/CF agents were light heads on a frozen RoBERTa-base (~56% MRDA accuracy),
about 10 points weaker than the plain seed models they were compared with. Seed ensembling
then explained all of the oracle headroom. The fair test of the agentic idea is:

    Does a capability-diverse ensemble (TM / CF / DS agents, all with the Stage-1 recipe)
    beat a seed-diverse ensemble of the same size and strength?

Each agent here is a full RoBERTa-large fine-tune with the Stage-1 recipe (history 45,
512 tokens, lr 2e-5, 5 epochs, batch 8) trained on

    loss = CE(dialogue act) + aux_weight * CE(capability target)

and a single DA prediction is exported in the same predictions.npz format as
`experiment_mrda_oracle_gap_diagnostics.py train-candidates`, so the existing oracle,
frontier and ensemble-size scripts analyse it unchanged.

Capability targets (TRAIN labels only; never model inputs)
---------------------------------------------------------
TM  turn management, 3-way {No Floor, Floor Continuation, New Floor}:
      Floor Continuation  previous utterance (same meeting, loader order) has the same speaker
      No Floor            speaker changed and the DA is Backchannel / Disruption
                          (MRDA Floor Grabber: No Floor unless the same speaker continues next)
      New Floor           otherwise
    Approximates the Qamar et al. (ACL 2025) rule used by the earlier TM agent; previous /
    next utterance are taken among the loader's labelled examples.
CF  communicative function, 3-way {Backward, Forward, Other}: deterministic coarsening of the
    DA label (MRDA mapping identical to the earlier CF agent; AMI mapping below is a default -
    pass --cf-map-json to use the mapping from your AMI scripts).
DS  dialogue structure (MRDA only): offset k (1..--ds-max-offset) to the closest preceding
    utterance that opens an adjacency pair this utterance answers ('a' part of a root for which
    the current utterance carries the 'b' part); class 0 = no link / beyond range. Offsets are
    counted over text-bearing utterances, i.e. the "[-k]" history lines of the input.

Design for a clean comparison
-----------------------------
* All agents use the same seed (default 42): same DA-head initialisation (created before the
  auxiliary head) and the same TRAIN data order. Their differences therefore come mainly from
  the auxiliary objective (plus GPU nondeterminism and dropout streams), not from the seed. Compare with the existing
  Stage-1-recipe seed ensemble (large_h45 seeds 42/44/46), whose differences come only from
  the seed. --aux-task none trains the matching no-auxiliary control with this exact code.
* DEV selects the epoch by DA macro-F1 (TEST never selects); TEST logits are computed only
  for the selected epoch.

Example
-------
  python experiment_capability_finetune.py --data-path data/meetings_ICSI \
      --output-dir results/mrda_oracle_gap --aux-task tm --seeds 42
  # AMI:  --base-module experiment_ami_roberta_cascades --data-path data/meetings_all --aux-task cf
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import shlex
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import experiment_mrda_oracle_gap_diagnostics as g

PROTOCOL = "capability_finetune_v1"
SPLITS = ("TRAIN", "DEV", "TEST")

TM_LABELS = ("No Floor", "Floor Continuation", "New Floor")
CF_LABELS = ("Backward", "Forward", "Other")
NO_FLOOR_DA = {"Backchannel", "Disruption"}

MRDA_CF = {
    "Forward": ["Statement", "Topic Change", "Y/N Question", "Wh-Question", "Or Question",
                "Or Clause After Y/N Question", "Open-ended Question", "Rhetorical Question", "Command",
                "Suggestion", "Commitment", "Follow Me", "Exclamation", "Apology", "Thanks", "Welcome",
                "Tag Question"],
    "Backward": ["Backchannel", "Acknowledgement", "Assessment/Appreciation", "Rhetorical Question Backchannel",
                 "Accept", "Partial Accept", "Affirmative Answer", "Reject", "Partial Reject",
                 "Dispreferred Answer", "Negative Answer", "Maybe", "No Knowledge", "Repetition Request",
                 "Understanding Check", "Repeat", "Mimic", "Summary", "Correct Misspeaking",
                 "Self-Correct Misspeaking", "Defending/Explanation", "Elaboration", "Collaborative Completion",
                 "Downplayer", "Sympathy"],
    "Other": ["Self Talk", "Third Party Talk", "Disruption", "About-Task", "Hold", "Floor Holder",
              "Floor Grabber", "Joke"],
}
# Default AMI mapping (DAMSL-style); replace with your AMI script's mapping via --cf-map-json if it differs.
AMI_CF = {
    "Forward": ["Inform", "Elicit-Inform", "Suggest", "Offer", "Elicit-Offer-Or-Suggestion",
                "Elicit-Assessment", "Elicit-Comment-Understanding"],
    "Backward": ["Backchannel", "Assess", "Comment-About-Understanding"],
    "Other": ["Stall", "Fragment", "Be-Positive", "Be-Negative", "Other"],
}
_ADJ_RE = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)[_\-]?([abAB])")


# =============================================================================
# Auxiliary targets
# =============================================================================

def speaker_of(e: Any) -> str:
    for a in ("speaker_id", "speaker", "participant", "participant_id"):
        v = getattr(e, a, None)
        if v not in (None, ""):
            return str(v)
    raise AttributeError(f"No speaker field on {type(e).__name__}.")


def tm_targets(rows: Sequence[Any]) -> np.ndarray:
    by_meeting: Dict[str, List[int]] = defaultdict(list)
    for i, e in enumerate(rows):
        by_meeting[e.meeting_id].append(i)
    out = np.full(len(rows), -1, dtype=np.int64)
    for idx in by_meeting.values():
        for pos, i in enumerate(idx):
            spk = speaker_of(rows[i])
            prev = speaker_of(rows[idx[pos - 1]]) if pos > 0 else None
            nxt = speaker_of(rows[idx[pos + 1]]) if pos + 1 < len(idx) else None
            lab = rows[i].label
            if prev is not None and prev == spk:
                out[i] = 1
            elif lab in NO_FLOOR_DA:
                out[i] = 0
            elif lab == "Floor Grabber":
                out[i] = 2 if nxt == spk else 0
            else:
                out[i] = 2
    return out


def cf_targets(rows: Sequence[Any], labels: Sequence[str], mapping: Dict[str, List[str]]) -> np.ndarray:
    lab2cf = {}
    for cf, members in mapping.items():
        if cf not in CF_LABELS:
            raise ValueError(f"CF classes must be {CF_LABELS}; got {cf!r}")
        for m in members:
            if m in lab2cf:
                raise ValueError(f"{m!r} mapped twice in the CF mapping.")
            lab2cf[m] = CF_LABELS.index(cf)
    missing = sorted(set(labels) - set(lab2cf))
    if missing:
        raise ValueError(f"No CF mapping for labels {missing}; pass --cf-map-json "
                         '{"Forward": [...], "Backward": [...], "Other": [...]}')
    return np.asarray([lab2cf[e.label] for e in rows], dtype=np.int64)


def ds_targets(rows: Sequence[Any], ns: argparse.Namespace, adjacency_field: str, max_offset: int) -> np.ndarray:
    """Offset to the 'a' part of an adjacency pair answered by this utterance; 0 = none."""
    data_path = Path(ns.data_path)
    files = [data_path] if data_path.is_file() else sorted(data_path.glob("*.json"))
    raw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for path in files:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        for r in g.base.extract_records(obj, path):
            mid = g.base.safe_str(r.get(ns.meeting_field))
            if mid:
                raw[mid].append(r)
    seq: Dict[str, List[List[tuple]]] = {}
    pos: Dict[str, Dict[str, int]] = {}
    n_with_field = 0
    for mid, records in raw.items():
        records = sorted(records, key=lambda r: (g.base.safe_float(r.get(ns.start_field), 0.0),
                                                 g.base.safe_float(r.get(ns.end_field), 0.0),
                                                 g.base.safe_str(r.get(ns.id_field), "")))
        s, p = [], {}
        for idx, r in enumerate(records):
            if not g.base.safe_str(r.get(ns.text_field)):
                continue
            rid = g.base.safe_str(r.get(ns.id_field), f"{mid}_{idx}")
            adj = g.base.safe_str(r.get(adjacency_field))
            n_with_field += bool(adj)
            p[rid] = len(s)
            s.append([(root, side.lower()) for root, side in _ADJ_RE.findall(adj)])
        seq[mid], pos[mid] = s, p
    if n_with_field == 0:
        raise ValueError(f"No '{adjacency_field}' annotations found; DS needs MRDA adjacency pairs.")
    out = np.zeros(len(rows), dtype=np.int64)
    for i, e in enumerate(rows):
        s, p = seq[e.meeting_id], pos[e.meeting_id]
        if e.record_id not in p:
            raise KeyError(f"Cannot place {e.unique_id} in the raw sequence.")
        j0 = p[e.record_id]
        b_roots = {root for root, side in s[j0] if side == "b"}
        if not b_roots:
            continue
        for k in range(1, max_offset + 1):
            j = j0 - k
            if j < 0:
                break
            if any(side == "a" and root in b_roots for root, side in s[j]):
                out[i] = k
                break
    return out


# =============================================================================
# Training
# =============================================================================

def main() -> None:
    args = build_parser().parse_args()
    args.base_argv = shlex.split(args.base_args)
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    splits, labels, ns = g.load_examples(args.data_path, args.history_size, args.no_progress, args.base_argv)
    l2i = {x: i for i, x in enumerate(labels)}
    ys = {s: np.asarray([l2i[e.label] for e in splits[s]], np.int64) for s in SPLITS}
    ids = {s: [e.unique_id for e in splits[s]] for s in SPLITS}
    texts = {s: [e.input_text for e in splits[s]] for s in SPLITS}

    aux = args.aux_task
    if aux == "tm":
        aux_names = TM_LABELS
        aux_y = {s: tm_targets(splits[s]) for s in SPLITS}
    elif aux == "cf":
        aux_names = CF_LABELS
        mapping = (json.loads(Path(args.cf_map_json).read_text()) if args.cf_map_json
                   else (MRDA_CF if set(labels) <= {m for v in MRDA_CF.values() for m in v} else AMI_CF))
        aux_y = {s: cf_targets(splits[s], labels, mapping) for s in SPLITS}
    elif aux == "ds":
        aux_names = tuple(["none"] + [f"-{k}" for k in range(1, args.ds_max_offset + 1)])
        aux_y = {s: ds_targets(splits[s], ns, args.adjacency_field, args.ds_max_offset) for s in SPLITS}
    else:
        aux_names, aux_y = (), None
    aux_stats = {}
    if aux_y is not None:
        for s in SPLITS:
            c = Counter(aux_y[s].tolist())
            aux_stats[s] = {str(aux_names[k] if k < len(aux_names) else k): int(v) for k, v in sorted(c.items())}
        print(f"Auxiliary task {aux}: TRAIN distribution {aux_stats['TRAIN']}")
        if aux == "ds":
            linked = float(np.mean(aux_y["TRAIN"] > 0))
            print(f"DS: {linked:.1%} of TRAIN utterances have an antecedent within {args.ds_max_offset} utterances")

    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tokenizer.truncation_side = "left"
    encoded = {s: tokenizer(texts[s], truncation=True, max_length=args.max_length)["input_ids"] for s in SPLITS}
    pad_id = tokenizer.pad_token_id

    class Enc(Dataset):
        def __init__(self, split):
            self.x, self.y = encoded[split], ys[split]
            self.a = aux_y[split] if aux_y is not None else np.zeros(len(self.y), np.int64)

        def __len__(self):
            return len(self.x)

        def __getitem__(self, i):
            return self.x[i], int(self.y[i]), int(self.a[i])

    def collate(rows):
        width = max(len(r[0]) for r in rows)
        x = torch.full((len(rows), width), pad_id, dtype=torch.long)
        m = torch.zeros((len(rows), width), dtype=torch.long)
        for i, (t, _y, _a) in enumerate(rows):
            x[i, :len(t)] = torch.tensor(t, dtype=torch.long)
            m[i, :len(t)] = 1
        return x, m, torch.tensor([r[1] for r in rows]), torch.tensor([r[2] for r in rows])

    class CapabilityModel(nn.Module):
        """Encoder + RoBERTa-style DA head (+ auxiliary head on the same dropped-out pooled vector)."""

        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(args.model_name, add_pooling_layer=False)
            h = self.encoder.config.hidden_size
            p = getattr(self.encoder.config, "hidden_dropout_prob", 0.1)
            self.dropout = nn.Dropout(p)
            self.da_dense = nn.Linear(h, h)        # created before the aux head: identical DA init
            self.da_out = nn.Linear(h, len(labels))  # across agents that share a seed
            self.aux_dense = nn.Linear(h, h) if aux_names else None
            self.aux_out = nn.Linear(h, len(aux_names)) if aux_names else None

        def forward(self, x, m):
            cls = self.dropout(self.encoder(input_ids=x, attention_mask=m).last_hidden_state[:, 0])
            da = self.da_out(self.dropout(torch.tanh(self.da_dense(cls))))
            if self.aux_out is None:
                return da, None
            return da, self.aux_out(self.dropout(torch.tanh(self.aux_dense(cls))))

    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if use_amp else torch.bfloat16

    @torch.no_grad()
    def predict(model, split):
        model.eval()
        loader = DataLoader(Enc(split), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate)
        da_all, aux_all = [], []
        for x, m, _y, _a in g.prog(loader, desc=f"Predict {split}", disable=args.no_progress, total=len(loader)):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                da, ax = model(x.to(device), m.to(device))
            da_all.append(da.float().cpu().numpy())
            if ax is not None:
                aux_all.append(ax.float().argmax(1).cpu().numpy())
        return np.concatenate(da_all), (np.concatenate(aux_all) if aux_all else None)

    condition = args.condition or (f"cap_{aux}_h{args.history_size}" if aux != "none" else f"mtplain_h{args.history_size}")
    recipe = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
              if k in ("model_name", "history_size", "max_length", "epochs", "learning_rate", "weight_decay",
                       "warmup_ratio", "batch_size", "grad_accum", "select_metric", "amp", "gradient_clip",
                       "aux_task", "aux_weight", "ds_max_offset", "cf_map_json")}
    data_meta = {s: g.sha1_json(list(zip(ids[s], texts[s]))) for s in SPLITS}

    for seed in args.seeds:
        run_dir = args.output_dir / "candidates" / condition / f"seed_{seed}"
        meta = {"protocol": PROTOCOL, "condition": condition, "seed": int(seed), "recipe": recipe,
                "labels": labels, "data": data_meta, "base_module": g.BASE_MODULE}
        marker, pred_file = run_dir / "complete.json", run_dir / "predictions.npz"
        if marker.exists() and pred_file.exists():
            if json.loads(marker.read_text()).get("metadata") == meta:
                print(f"[{condition} seed {seed}] complete; reusing.")
                continue
            if not args.overwrite:
                raise ValueError(f"{run_dir} holds a different recipe; use another --condition or --overwrite.")
        run_dir.mkdir(parents=True, exist_ok=True)

        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = CapabilityModel().to(device)
        if args.gradient_checkpointing:
            model.encoder.gradient_checkpointing_enable()
        gen = torch.Generator(); gen.manual_seed(int(seed))
        loader = DataLoader(Enc("TRAIN"), batch_size=args.batch_size, shuffle=True, collate_fn=collate, generator=gen)
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        params = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
                   "weight_decay": args.weight_decay},
                  {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
                   "weight_decay": 0.0}]
        opt = torch.optim.AdamW(params, lr=args.learning_rate)
        steps = math.ceil(len(loader) / args.grad_accum) * args.epochs
        sched = get_linear_schedule_with_warmup(opt, int(args.warmup_ratio * steps), steps)
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)
        ce = nn.CrossEntropyLoss()

        history, best, t0 = [], None, time.time()
        for epoch in range(1, args.epochs + 1):
            model.train()
            tot_da = tot_aux = 0.0
            n = 0
            opt.zero_grad(set_to_none=True)
            it = g.prog(loader, desc=f"{condition} s{seed} ep{epoch}", disable=args.no_progress, total=len(loader))
            for step, (x, m, yb, ab) in enumerate(it, start=1):
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    da, ax = model(x.to(device), m.to(device))
                l_da = ce(da.float(), yb.to(device))
                loss = l_da
                if ax is not None:
                    l_aux = ce(ax.float(), ab.to(device))
                    loss = loss + args.aux_weight * l_aux
                    tot_aux += float(l_aux.detach()) * len(yb)
                scaler.scale(loss / args.grad_accum).backward()
                tot_da += float(l_da.detach()) * len(yb)
                n += len(yb)
                if step % args.grad_accum == 0 or step == len(loader):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
                    scaler.step(opt); scaler.update(); sched.step()
                    opt.zero_grad(set_to_none=True)
            dev_logits, dev_aux = predict(model, "DEV")
            dm = g.metrics(ys["DEV"], dev_logits.argmax(1), len(labels))
            row = {"epoch": epoch, "train_da_loss": tot_da / n, "train_aux_loss": (tot_aux / n) if aux_names else None,
                   **{f"DEV_{k}": v for k, v in dm.items()},
                   "DEV_aux_accuracy": float(np.mean(dev_aux == aux_y["DEV"])) if dev_aux is not None else None,
                   "minutes": (time.time() - t0) / 60}
            history.append(row)
            print(json.dumps(row))
            score = dm[args.select_metric]
            if best is None or score > best["score"] + 1e-12:
                test_logits, test_aux = predict(model, "TEST")
                best = {"score": score, "epoch": epoch, "dev": dev_logits, "test": test_logits,
                        "test_aux_accuracy": float(np.mean(test_aux == aux_y["TEST"])) if test_aux is not None else None,
                        "dev_aux_accuracy": row["DEV_aux_accuracy"]}
        np.savez_compressed(pred_file, dev_ids=np.asarray(ids["DEV"]), dev_logits=best["dev"].astype(np.float32),
                            test_ids=np.asarray(ids["TEST"]), test_logits=best["test"].astype(np.float32),
                            labels=np.asarray(labels))
        pd.DataFrame(history).to_csv(run_dir / "epoch_history.csv", index=False)
        g.write_json(marker, {"metadata": meta, "best_epoch": best["epoch"], "aux_target_distribution": aux_stats,
                              "DEV_aux_accuracy": best["dev_aux_accuracy"], "TEST_aux_accuracy": best["test_aux_accuracy"],
                              "history": history})
        print(f"[{condition} seed {seed}] best epoch {best['epoch']} -> {pred_file}")
        del model, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-path", type=Path, default=Path("data/meetings_ICSI"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--base-module", default=g.BASE_MODULE)
    p.add_argument("--base-args", default="")
    p.add_argument("--aux-task", choices=["tm", "cf", "ds", "none"], required=True)
    p.add_argument("--aux-weight", type=float, default=0.25)
    p.add_argument("--condition", default=None, help="Default: cap_<task>_h<history> (none: mtplain_h<history>).")
    p.add_argument("--cf-map-json", default=None)
    p.add_argument("--adjacency-field", default="adjacency")
    p.add_argument("--ds-max-offset", type=int, default=20)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--model-name", default="FacebookAI/roberta-large")
    p.add_argument("--history-size", type=int, default=45)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--gradient-clip", type=float, default=1.0)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--select-metric", choices=["macro_f1", "accuracy"], default="macro_f1")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


if __name__ == "__main__":
    main()
