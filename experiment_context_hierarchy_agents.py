#!/usr/bin/env python3
"""Two literature-motivated agents for dialogue-act recognition (MRDA / AMI).

Motivation: Zelasko, Pappagari & Dehak (TACL 2021), "What helps transformers recognize
conversational structure?", find that (i) broader dialogue context is the main modelling lever
and helps infrequent classes most, and (ii) label-set granularity dominates classification
difficulty (MRDA macro-F1 85.7 / 64.5 / 40.7 for 5 / 12 / 51 labels; annotator agreement is only
reported for the coarse set). Our Stage 1 sees 45 previous utterances but truncates to 512 tokens
(mean serialized length ~734 tokens, 99% truncated), and no agent uses the label hierarchy.

--agent long_context  (LONG-CONTEXT AGENT)
    Longformer-large (RoBERTa-large initialised) over a causal history of --history-size previous
    utterances and --max-length tokens (left truncation keeps the current utterance). Global
    attention on <s> and (default) on the current utterance's tokens. Ablation built in:
        lf_h45_l512    same context budget as Stage 1 -> isolates the architecture
        lf_h120_l2048  4x token budget             -> the context effect (vs lf_h45_l512)
        lf_h240_l4096  optional, 8x
--agent hierarchy     (LABEL-HIERARCHY AGENT)
    RoBERTa-large with the Stage-1 recipe and two heads: fine (all DA classes) and coarse
    (MRDA general tag of the code segment that defines the fine label, 12-way, or --coarse-level
    basic: Statement/Question/Backchannel/Floor/Disruption; AMI: the 6 standard AMI groups).
    loss = CE(fine) + --coarse-weight * CE(coarse). One training run exports TWO conditions:
        hier_mt_h45    fine head only (multitask regularisation; ablation)
        hier_poe_h45   product of experts: log p_fine(c) + beta * log p_coarse(parent(c))
    parent(c) = the most frequent coarse class of fine class c in TRAIN; beta = --poe-beta
    (fixed a priori, default 1.0; not tuned on DEV).

Both agents: causal input, DEV selects the epoch by fine macro-F1, TEST logits are computed only
for the selected epoch. Predictions are written as
    <output-dir>/candidates/<condition>/seed_<seed>/predictions.npz   (dev/test ids + logits)
so experiment_mrda_oracle_gap_diagnostics.py analyze, experiment_mrda_soft_fusion_frontier.py and
experiment_ensemble_size.py analyse them unchanged. complete.json stores standalone DEV/TEST
metrics, the coarse accuracy and the fine->coarse purity table.

Examples
  python experiment_context_hierarchy_agents.py --agent long_context --history-size 120 --max-length 2048 \
      --data-path data/meetings_ICSI --output-dir results/mrda_oracle_gap
  python experiment_context_hierarchy_agents.py --agent hierarchy --data-path data/meetings_ICSI \
      --output-dir results/mrda_oracle_gap
  AMI: add --base-module experiment_ami_roberta_cascades --data-path data/meetings_all
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shlex
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

import experiment_mrda_oracle_gap_diagnostics as g

PROTOCOL = "context_hierarchy_agents_v1"
SPLITS = ("TRAIN", "DEV", "TEST")
MRDA_BASIC = {"s": "Statement", "qy": "Question", "qw": "Question", "qh": "Question", "qo": "Question",
              "qr": "Question", "qrr": "Question", "b": "Backchannel", "fh": "Floor", "fg": "Floor",
              "h": "Floor", "%": "Disruption"}
AMI_GROUPS = {"Inform": "information", "Elicit-Inform": "information",
              "Suggest": "action", "Offer": "action", "Elicit-Offer-Or-Suggestion": "action",
              "Assess": "comment", "Comment-About-Understanding": "comment", "Elicit-Assessment": "comment",
              "Elicit-Comment-Understanding": "comment", "Be-Positive": "social", "Be-Negative": "social",
              "Backchannel": "minor", "Stall": "minor", "Fragment": "minor", "Other": "other"}


# =============================================================================
# Coarse labels
# =============================================================================

def mrda_general_of_code(raw_code: str) -> str:
    """General tag of the code segment that defines the 50-class label (mirrors the base derivation)."""
    floor_codes = set(getattr(g.base, "FLOOR_MECHANISM_CODES", {"fh", "fg", "h"}))
    segs = [s.strip() for s in str(raw_code).split("|") if s.strip()]
    if not segs:
        return "?"
    sel = segs[0]
    if len(segs) > 1 and g.base._mrda_general_code(segs[0]) in floor_codes:
        sel = segs[-1]
    gen = g.base._mrda_general_code(sel)
    return "%" if gen.startswith("%") else gen


def coarse_targets(splits: Dict[str, List[Any]], labels: Sequence[str], args) -> Tuple[Dict[str, np.ndarray], List[str],
                                                                                        np.ndarray, pd.DataFrame]:
    """Per-example coarse label, coarse class list, parent index per fine class, purity table."""
    if args.coarse_map_json:
        fine2coarse = json.loads(Path(args.coarse_map_json).read_text())
        coarse_of = {s: [fine2coarse[e.label] for e in splits[s]] for s in SPLITS}
        source = "json"
    elif set(labels) <= set(AMI_GROUPS):
        coarse_of = {s: [AMI_GROUPS[e.label] for e in splits[s]] for s in SPLITS}
        source = "ami_groups"
    elif all(getattr(e, "raw_dialogue_act_code", "") for e in splits["TRAIN"][:200]) and hasattr(g.base, "_mrda_general_code"):
        coarse_of = {}
        for s in SPLITS:
            gens = [mrda_general_of_code(e.raw_dialogue_act_code) for e in splits[s]]
            coarse_of[s] = [MRDA_BASIC.get(x, x) for x in gens] if args.coarse_level == "basic" else gens
        source = f"mrda_raw_code_{args.coarse_level}"
    else:
        raise ValueError("Cannot derive coarse labels; pass --coarse-map-json {fine_label: coarse_label}.")
    counts = Counter(coarse_of["TRAIN"])
    coarse = sorted(c for c, n in counts.items() if n >= args.min_coarse_count)
    other = "__other__"
    if any(c not in coarse for s in SPLITS for c in coarse_of[s]):
        coarse.append(other)
    c2i = {c: i for i, c in enumerate(coarse)}
    y = {s: np.asarray([c2i.get(c, c2i.get(other, 0)) for c in coarse_of[s]], np.int64) for s in SPLITS}
    l2i = {x: i for i, x in enumerate(labels)}
    joint = np.zeros((len(labels), len(coarse)))
    for e, c in zip(splits["TRAIN"], y["TRAIN"]):
        joint[l2i[e.label], c] += 1
    parent = np.where(joint.sum(1) > 0, joint.argmax(1), 0)
    purity = pd.DataFrame({"fine_label": labels, "train_count": joint.sum(1).astype(int),
                           "parent": [coarse[p] for p in parent],
                           "parent_share": joint.max(1) / np.maximum(joint.sum(1), 1)})
    print(f"Coarse labels ({source}): {len(coarse)} classes; TRAIN-weighted fine->coarse purity "
          f"{float((joint.max(1)).sum() / joint.sum()):.4f}")
    return y, coarse, parent, purity


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    args = build_parser().parse_args()
    args.base_argv = shlex.split(args.base_args)
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    if args.model_name is None:
        args.model_name = "allenai/longformer-large-4096" if args.agent == "long_context" else "FacebookAI/roberta-large"
    splits, labels, _ns = g.load_examples(args.data_path, args.history_size, args.no_progress, args.base_argv)
    L = len(labels)
    l2i = {x: i for i, x in enumerate(labels)}
    ys = {s: np.asarray([l2i[e.label] for e in splits[s]], np.int64) for s in SPLITS}
    ids = {s: [e.unique_id for e in splits[s]] for s in SPLITS}
    texts = {s: [e.input_text for e in splits[s]] for s in SPLITS}

    hier = args.agent == "hierarchy"
    if hier:
        cy, coarse_names, parent, purity = coarse_targets(splits, labels, args)
    else:
        cy, coarse_names, parent, purity = None, [], None, None

    config = AutoConfig.from_pretrained(args.model_name)
    is_longformer = config.model_type == "longformer"
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tokenizer.truncation_side = "left"
    print(f"Tokenising (history={args.history_size}, max_length={args.max_length}, model={args.model_name})")
    encoded = {s: tokenizer(texts[s], truncation=True, max_length=args.max_length)["input_ids"] for s in SPLITS}
    # Number of trailing tokens belonging to the current utterance (for global attention + audit).
    cur_len = {}
    for s in SPLITS:
        cur = [('"current"' + t.split('"current"', 1)[1]) if '"current"' in t else t for t in texts[s]]
        cur_len[s] = np.asarray([len(x) for x in tokenizer(cur, add_special_tokens=False)["input_ids"]])
    audit = {}
    for s in SPLITS:
        full = np.asarray([len(x) for x in tokenizer(texts[s], add_special_tokens=False)["input_ids"]])
        audit[s] = {"mean_tokens_untruncated": float(full.mean()),
                    "share_history_truncated": float(np.mean(full > args.max_length - 2)),
                    "current_truncated": int(np.sum(cur_len[s] > args.max_length - 2)),
                    "mean_history_utterances_visible": None}
    # Estimate visible history lines after truncation.
    for s in SPLITS:
        sample = np.random.default_rng(0).choice(len(texts[s]), size=min(2000, len(texts[s])), replace=False)
        vis = []
        for i in sample:
            dec = tokenizer.decode(encoded[s][i], skip_special_tokens=True)
            vis.append(dec.count("\n"))
        audit[s]["mean_history_utterances_visible"] = float(np.mean(vis))
    print("Truncation audit:", json.dumps(audit))

    pad_id = tokenizer.pad_token_id

    class Enc(Dataset):
        def __init__(self, split):
            self.split = split

        def __len__(self):
            return len(encoded[self.split])

        def __getitem__(self, i):
            s = self.split
            return (encoded[s][i], int(ys[s][i]), int(cy[s][i]) if cy is not None else 0, int(cur_len[s][i]))

    def collate(rows):
        width = max(len(r[0]) for r in rows)
        x = torch.full((len(rows), width), pad_id, dtype=torch.long)
        m = torch.zeros((len(rows), width), dtype=torch.long)
        gm = torch.zeros((len(rows), width), dtype=torch.long)
        for i, (t, _y, _c, n_cur) in enumerate(rows):
            n = len(t)
            x[i, :n] = torch.tensor(t, dtype=torch.long)
            m[i, :n] = 1
            gm[i, 0] = 1
            if args.global_current:
                gm[i, max(1, n - 1 - n_cur):n - 1] = 1  # current utterance tokens before </s>
        return x, m, gm, torch.tensor([r[1] for r in rows]), torch.tensor([r[2] for r in rows])

    class Agent(nn.Module):
        def __init__(self):
            super().__init__()
            kw = {"add_pooling_layer": False} if config.model_type in ("roberta", "longformer", "bert") else {}
            self.encoder = AutoModel.from_pretrained(args.model_name, **kw)
            h = self.encoder.config.hidden_size
            self.dropout = nn.Dropout(getattr(self.encoder.config, "hidden_dropout_prob", 0.1))
            self.fine_dense, self.fine_out = nn.Linear(h, h), nn.Linear(h, L)
            if hier:
                self.coarse_dense, self.coarse_out = nn.Linear(h, h), nn.Linear(h, len(coarse_names))

        def forward(self, x, m, gm):
            kw = {"global_attention_mask": gm} if is_longformer else {}
            cls = self.dropout(self.encoder(input_ids=x, attention_mask=m, **kw).last_hidden_state[:, 0])
            fine = self.fine_out(self.dropout(torch.tanh(self.fine_dense(cls))))
            if not hier:
                return fine, None
            return fine, self.coarse_out(self.dropout(torch.tanh(self.coarse_dense(cls))))

    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if use_amp else torch.bfloat16

    @torch.no_grad()
    def predict(model, split):
        model.eval()
        loader = DataLoader(Enc(split), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate)
        f_all, c_all = [], []
        for x, m, gm, _y, _c in g.prog(loader, desc=f"Predict {split}", disable=args.no_progress, total=len(loader)):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                f, c = model(x.to(device), m.to(device), gm.to(device))
            f_all.append(f.float().cpu().numpy())
            if c is not None:
                c_all.append(c.float().cpu().numpy())
        return np.concatenate(f_all), (np.concatenate(c_all) if c_all else None)

    def log_softmax(z):
        z = z - z.max(1, keepdims=True)
        return z - np.log(np.exp(z).sum(1, keepdims=True))

    tag = f"h{args.history_size}"
    if args.agent == "long_context":
        conditions = {"main": args.condition or f"lf_h{args.history_size}_l{args.max_length}"}
    else:
        base_name = args.condition or f"hier_{args.coarse_level}"
        conditions = {"mt": f"{base_name}_mt_{tag}", "poe": f"{base_name}_poe_{tag}"}
    recipe = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
              if k in ("agent", "model_name", "history_size", "max_length", "epochs", "learning_rate",
                       "weight_decay", "warmup_ratio", "batch_size", "grad_accum", "select_metric", "amp",
                       "gradient_clip", "global_current", "coarse_level", "coarse_weight", "poe_beta",
                       "coarse_map_json", "min_coarse_count")}
    data_meta = {s: g.sha1_json(list(zip(ids[s], texts[s]))) for s in SPLITS}

    for seed in args.seeds:
        dirs = {k: args.output_dir / "candidates" / v / f"seed_{seed}" for k, v in conditions.items()}
        meta = {"protocol": PROTOCOL, "conditions": conditions, "seed": int(seed), "recipe": recipe,
                "labels": labels, "data": data_meta, "base_module": g.BASE_MODULE}
        markers = [d / "complete.json" for d in dirs.values()]
        if all(mk.exists() for mk in markers):
            if all(json.loads(mk.read_text()).get("metadata") == meta for mk in markers):
                print(f"[{conditions} seed {seed}] complete; reusing.")
                continue
            if not args.overwrite:
                raise ValueError(f"{list(dirs.values())} hold a different recipe; use --condition or --overwrite.")
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = Agent().to(device)
        if args.gradient_checkpointing:
            model.encoder.gradient_checkpointing_enable()
        gen = torch.Generator(); gen.manual_seed(int(seed))
        loader = DataLoader(Enc("TRAIN"), batch_size=args.batch_size, shuffle=True, collate_fn=collate, generator=gen)
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        groups = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
                   "weight_decay": args.weight_decay},
                  {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
                   "weight_decay": 0.0}]
        opt = torch.optim.AdamW(groups, lr=args.learning_rate)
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
            tf = tc = 0.0
            n = 0
            opt.zero_grad(set_to_none=True)
            it = g.prog(loader, desc=f"{args.agent} s{seed} ep{epoch}", disable=args.no_progress, total=len(loader))
            for step, (x, m, gm, yb, cb) in enumerate(it, start=1):
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    f, c = model(x.to(device), m.to(device), gm.to(device))
                lf = ce(f.float(), yb.to(device))
                loss = lf
                if c is not None:
                    lc = ce(c.float(), cb.to(device))
                    loss = loss + args.coarse_weight * lc
                    tc += float(lc.detach()) * len(yb)
                scaler.scale(loss / args.grad_accum).backward()
                tf += float(lf.detach()) * len(yb)
                n += len(yb)
                if step % args.grad_accum == 0 or step == len(loader):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
                    scaler.step(opt); scaler.update(); sched.step()
                    opt.zero_grad(set_to_none=True)
            dev_f, dev_c = predict(model, "DEV")
            dm = g.metrics(ys["DEV"], dev_f.argmax(1), L)
            row = {"epoch": epoch, "train_fine_loss": tf / n, "train_coarse_loss": (tc / n) if hier else None,
                   **{f"DEV_{k}": v for k, v in dm.items()}, "minutes": (time.time() - t0) / 60}
            if hier:
                row["DEV_coarse_accuracy"] = float(np.mean(dev_c.argmax(1) == cy["DEV"]))
                poe = log_softmax(dev_f) + args.poe_beta * log_softmax(dev_c)[:, parent]
                row.update({f"DEV_poe_{k}": v for k, v in g.metrics(ys["DEV"], poe.argmax(1), L).items()})
            history.append(row)
            print(json.dumps(row))
            score = dm[args.select_metric]
            if best is None or score > best["score"] + 1e-12:
                test_f, test_c = predict(model, "TEST")
                best = {"score": score, "epoch": epoch, "dev_f": dev_f, "dev_c": dev_c, "test_f": test_f, "test_c": test_c}

        outputs = {}
        if hier:
            outputs["mt"] = (best["dev_f"], best["test_f"])
            outputs["poe"] = tuple(log_softmax(best[f"{s}_f"]) + args.poe_beta * log_softmax(best[f"{s}_c"])[:, parent]
                                   for s in ("dev", "test"))
        else:
            outputs["main"] = (best["dev_f"], best["test_f"])
        for key, (dev_logits, test_logits) in outputs.items():
            d = dirs[key]
            np.savez_compressed(d / "predictions.npz", dev_ids=np.asarray(ids["DEV"]),
                                dev_logits=dev_logits.astype(np.float32), test_ids=np.asarray(ids["TEST"]),
                                test_logits=test_logits.astype(np.float32), labels=np.asarray(labels))
            standalone = {sp: g.metrics(ys[sp.upper()], lg.argmax(1), L)
                          for sp, lg in (("dev", dev_logits), ("test", test_logits))}
            info = {"metadata": meta, "condition": conditions[key], "best_epoch": best["epoch"],
                    "standalone": standalone, "truncation_audit": audit, "history": history}
            if hier:
                info["coarse_classes"] = coarse_names
                info["coarse_accuracy"] = {sp: float(np.mean(best[f"{sp}_c"].argmax(1) == cy[sp.upper()]))
                                           for sp in ("dev", "test")}
                purity.to_csv(d / "fine_to_coarse_purity.csv", index=False)
            pd.DataFrame(history).to_csv(d / "epoch_history.csv", index=False)
            g.write_json(d / "complete.json", info)
            print(f"[{conditions[key]} seed {seed}] epoch {best['epoch']}: "
                  f"DEV acc {standalone['dev']['accuracy']:.4f} mF1 {standalone['dev']['macro_f1']:.4f} | "
                  f"TEST acc {standalone['test']['accuracy']:.4f} mF1 {standalone['test']['macro_f1']:.4f}")
        del model, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agent", choices=["long_context", "hierarchy"], required=True)
    p.add_argument("--data-path", type=Path, default=Path("data/meetings_ICSI"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--base-module", default=g.BASE_MODULE)
    p.add_argument("--base-args", default="")
    p.add_argument("--condition", default=None, help="Condition name (prefix for hierarchy).")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--model-name", default=None,
                   help="Default: allenai/longformer-large-4096 (long_context) or FacebookAI/roberta-large (hierarchy).")
    p.add_argument("--history-size", type=int, default=45)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--global-current", action=argparse.BooleanOptionalAction, default=True,
                   help="Longformer: global attention on the current utterance's tokens (plus <s>).")
    p.add_argument("--coarse-level", choices=["general", "basic"], default="general",
                   help="MRDA coarse level: general tags (~12) or basic 5 classes. Ignored for AMI groups / JSON maps.")
    p.add_argument("--coarse-map-json", default=None, help="Optional {fine_label: coarse_label} mapping.")
    p.add_argument("--min-coarse-count", type=int, default=20)
    p.add_argument("--coarse-weight", type=float, default=0.5)
    p.add_argument("--poe-beta", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=32)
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
