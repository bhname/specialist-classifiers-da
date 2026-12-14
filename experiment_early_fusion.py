#!/usr/bin/env python3
"""Early fusion: RoBERTa-large Stage-1 recipe + per-utterance acoustic/timing features inside the model.

Question
--------
The late-fusion agents (timing / prosody / WavLM agents fused with Stage 1 and the seed ensemble)
add +0.5-0.65 accuracy beyond the seed ensemble. Is a separate agent needed, or does the same
information help just as much when it is fed into the classifier during fine-tuning?

Model (identical to the mtplain control except for one zero-initialised term)
-----------------------------------------------------------------------------
  cls = dropout(encoder(text with 45 history lines)[CLS])
  da  = da_out(dropout(tanh(da_dense(cls) + acoustic_proj(a))))
acoustic_proj = Linear(d, 256) -> GELU -> Dropout -> Linear(256, H), the LAST layer initialised to
zero, so training starts exactly from the text model. The DA head is created before acoustic_proj,
so with the same seed it gets the same initialisation as the mtplain control
(experiment_capability_finetune.py --aux-task none). Encoder and DA head use the Stage-1 recipe
(lr 2e-5); acoustic_proj uses --fusion-lr (default 1e-4) because it starts from zero.

Per-utterance feature vector a (all causal: the utterance itself and earlier speech only)
  timing   14 turn-timing features (same definition as the timing agent; all speakers' speech)
  prosody  timing + 95 eGeMAPS(+speaker-z) features from extract_prosody_features.py
  wavlm    prosody + WavLM embedding reduced to --wavlm-pca dims (PCA fitted on TRAIN)
  none     no features (control; reproduces the mtplain model up to dropout RNG)
Each feature is standardised on TRAIN and clipped to [-5, 5]; missing values become 0 and an
indicator per block marks them. Predictions use the same predictions.npz format as all other
candidates, so the compare / frontier / timing-agent scripts read them unchanged.

Example
  python experiment_early_fusion.py --data-path data/meetings_ICSI --output-dir results/mrda_oracle_gap \
      --features prosody --prosody-npz results/mrda_prosody_egemaps.npz --seeds 42 44 46
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shlex
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import experiment_mrda_oracle_gap_diagnostics as g
import experiment_oracle_gap_attribution as att

PROTOCOL = "early_fusion_v1"
SPLITS = ("TRAIN", "DEV", "TEST")


# =============================================================================
# Features (no torch needed; testable on CPU)
# =============================================================================

def timing_matrix(splits, ns) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    import experiment_timing_agent as ta
    streams = None
    try:
        streams = ta.raw_streams(ns)
    except Exception as exc:
        print(f"NOTE: raw records unavailable ({type(exc).__name__}: {exc}); using labelled examples.")
    if streams is None:
        streams = ta.labelled_streams(splits)
    X, miss = {}, {}
    for s in SPLITS:
        M = np.zeros((len(splits[s]), len(ta.TIMING_FEATURES)))
        mm = np.ones(len(splits[s]), bool)
        for k, e in enumerate(splits[s]):
            st = streams.get(e.meeting_id)
            i = st.pos.get(e.record_id) if st is not None else None
            if i is None and st is not None:
                s0, e0 = att.times_of(e)
                if s0 is not None and e0 is not None:
                    i = st.key.get((round(s0, 2), round(e0, 2), att.speaker_of(e)))
            if i is not None:
                M[k] = ta.timing_row(st, i)
                mm[k] = False
        X[s], miss[s] = M, mm
        print(f"timing {s}: {1 - mm.mean():.1%} covered")
    return X, miss


def aligned(npz_ids, arr, splits) -> Dict[str, np.ndarray]:
    index = {u: i for i, u in enumerate(npz_ids)}
    out = {}
    for s in SPLITS:
        A = np.full((len(splits[s]), arr.shape[1]), np.nan, np.float64)
        hit = [(k, index[e.unique_id]) for k, e in enumerate(splits[s]) if e.unique_id in index]
        if hit:
            rk, rp = zip(*hit)
            A[list(rk)] = arr[list(rp)]
        A[~np.isfinite(A)] = np.nan
        out[s] = A
    return out


def standardise(blocks: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """TRAIN mean/std; NaN -> 0 plus one missing indicator per block; clip to [-5, 5]."""
    tr = blocks["TRAIN"]
    mu = np.nanmean(tr, 0)
    sd = np.nanstd(tr, 0)
    keep = np.isfinite(mu) & np.isfinite(sd) & (sd > 1e-8)
    out = {}
    for s, A in blocks.items():
        Z = (A[:, keep] - mu[keep]) / sd[keep]
        missing = ~np.isfinite(Z).all(1)
        Z = np.clip(np.nan_to_num(Z, nan=0.0), -5, 5)
        out[s] = np.hstack([Z, missing[:, None].astype(np.float64)])
    return out, [f"f{i}" for i in range(int(keep.sum()))] + ["missing"]


def build_feature_vectors(args, splits, ns) -> Tuple[Dict[str, np.ndarray], Dict]:
    if args.features == "none":
        return {s: np.zeros((len(splits[s]), 0), np.float32) for s in SPLITS}, {"dims": 0}
    parts: List[Dict[str, np.ndarray]] = []
    info = {}
    T, tmiss = timing_matrix(splits, ns)
    for s in SPLITS:
        T[s][tmiss[s]] = np.nan
    Tz, tn = standardise(T)
    parts.append(Tz)
    info["timing_dims"] = len(tn)
    if args.features in ("prosody", "wavlm"):
        if not args.prosody_npz:
            raise SystemExit("--prosody-npz is required for --features prosody|wavlm")
        z = np.load(args.prosody_npz, allow_pickle=False)
        ids = [str(x) for x in z["ids"]]
        Pz, pn = standardise(aligned(ids, z["X"].astype(np.float64), splits))
        parts.append(Pz)
        info["prosody_dims"] = len(pn)
        if args.features == "wavlm":
            if "W" not in z.files:
                raise SystemExit(f"{args.prosody_npz} has no WavLM embeddings (W).")
            W = aligned(ids, z["W"].astype(np.float64), splits)
            from sklearn.decomposition import PCA
            from sklearn.preprocessing import StandardScaler
            ok = np.isfinite(W["TRAIN"]).all(1)
            sc = StandardScaler().fit(W["TRAIN"][ok])
            pca = PCA(n_components=args.wavlm_pca, random_state=0).fit(sc.transform(W["TRAIN"][ok]))
            Wp = {}
            for s in SPLITS:
                Zs = np.full((len(W[s]), args.wavlm_pca), np.nan)
                good = np.isfinite(W[s]).all(1)
                if good.any():
                    Zs[good] = pca.transform(sc.transform(W[s][good]))
                Wp[s] = Zs
            Wz, wn = standardise(Wp)
            parts.append(Wz)
            info["wavlm_dims"] = len(wn)
            info["wavlm_pca_explained"] = float(pca.explained_variance_ratio_.sum())
    out = {s: np.hstack([p[s] for p in parts]).astype(np.float32) for s in SPLITS}
    info["dims"] = int(out["TRAIN"].shape[1])
    return out, info


# =============================================================================
# Training (mirrors experiment_capability_finetune.py --aux-task none)
# =============================================================================

def main() -> None:
    args = build_parser().parse_args()
    args.base_argv = shlex.split(args.base_args)
    splits, labels, ns = g.load_examples(args.data_path, args.history_size, args.no_progress, args.base_argv)
    feats, finfo = build_feature_vectors(args, splits, ns)
    print(f"Early-fusion features '{args.features}': {finfo}")
    if args.features_only:
        return

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    l2i = {x: i for i, x in enumerate(labels)}
    ys = {s: np.asarray([l2i[e.label] for e in splits[s]], np.int64) for s in SPLITS}
    ids = {s: [e.unique_id for e in splits[s]] for s in SPLITS}
    texts = {s: [e.input_text for e in splits[s]] for s in SPLITS}
    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tokenizer.truncation_side = "left"
    encoded = {s: tokenizer(texts[s], truncation=True, max_length=args.max_length)["input_ids"] for s in SPLITS}
    pad_id = tokenizer.pad_token_id
    d_feat = feats["TRAIN"].shape[1]

    class Enc(Dataset):
        def __init__(self, split):
            self.x, self.y, self.a = encoded[split], ys[split], feats[split]

        def __len__(self):
            return len(self.x)

        def __getitem__(self, i):
            return self.x[i], int(self.y[i]), self.a[i]

    def collate(rows):
        width = max(len(r[0]) for r in rows)
        x = torch.full((len(rows), width), pad_id, dtype=torch.long)
        m = torch.zeros((len(rows), width), dtype=torch.long)
        for i, (t, _y, _a) in enumerate(rows):
            x[i, :len(t)] = torch.tensor(t, dtype=torch.long)
            m[i, :len(t)] = 1
        a = torch.from_numpy(np.stack([r[2] for r in rows])) if d_feat else torch.zeros((len(rows), 0))
        return x, m, torch.tensor([r[1] for r in rows]), a

    class EarlyFusionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(args.model_name, add_pooling_layer=False)
            h = self.encoder.config.hidden_size
            p = getattr(self.encoder.config, "hidden_dropout_prob", 0.1)
            self.dropout = nn.Dropout(p)
            self.da_dense = nn.Linear(h, h)          # same creation order as the mtplain control
            self.da_out = nn.Linear(h, len(labels))
            if d_feat:
                last = nn.Linear(args.fusion_hidden, h)
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)
                self.acoustic_proj = nn.Sequential(nn.Linear(d_feat, args.fusion_hidden), nn.GELU(),
                                                   nn.Dropout(args.fusion_dropout), last)
            else:
                self.acoustic_proj = None

        def forward(self, x, m, a):
            cls = self.dropout(self.encoder(input_ids=x, attention_mask=m).last_hidden_state[:, 0])
            z = self.da_dense(cls)
            if self.acoustic_proj is not None:
                z = z + self.acoustic_proj(a.to(z.dtype))
            return self.da_out(self.dropout(torch.tanh(z)))

    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if use_amp else torch.bfloat16

    @torch.no_grad()
    def predict(model, split):
        model.eval()
        loader = DataLoader(Enc(split), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate)
        out = []
        for x, m, _y, a in g.prog(loader, desc=f"Predict {split}", disable=args.no_progress, total=len(loader)):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out.append(model(x.to(device), m.to(device), a.to(device)).float().cpu().numpy())
        return np.concatenate(out)

    condition = args.condition or f"ef_{args.features}_h{args.history_size}"
    recipe = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
              if k in ("model_name", "history_size", "max_length", "epochs", "learning_rate", "weight_decay",
                       "warmup_ratio", "batch_size", "grad_accum", "select_metric", "amp", "gradient_clip",
                       "features", "prosody_npz", "wavlm_pca", "fusion_hidden", "fusion_dropout", "fusion_lr")}
    data_meta = {s: g.sha1_json(list(zip(ids[s], texts[s]))) for s in SPLITS}

    for seed in args.seeds:
        run_dir = args.output_dir / "candidates" / condition / f"seed_{seed}"
        meta = {"protocol": PROTOCOL, "condition": condition, "seed": int(seed), "recipe": recipe,
                "labels": labels, "data": data_meta, "base_module": g.BASE_MODULE, "features": finfo}
        marker, pred_file = run_dir / "complete.json", run_dir / "predictions.npz"
        if marker.exists() and pred_file.exists():
            if json.loads(marker.read_text()).get("metadata") == json.loads(json.dumps(meta)):
                print(f"[{condition} seed {seed}] complete; reusing.")
                continue
            if not args.overwrite:
                raise ValueError(f"{run_dir} holds a different recipe; use another --condition or --overwrite.")
        run_dir.mkdir(parents=True, exist_ok=True)

        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = EarlyFusionModel().to(device)
        if args.gradient_checkpointing:
            model.encoder.gradient_checkpointing_enable()
        gen = torch.Generator(); gen.manual_seed(int(seed))
        loader = DataLoader(Enc("TRAIN"), batch_size=args.batch_size, shuffle=True, collate_fn=collate, generator=gen)
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        fusion = {id(p) for p in (model.acoustic_proj.parameters() if model.acoustic_proj is not None else [])}
        named = [(n, p) for n, p in model.named_parameters()]
        groups = [
            {"params": [p for n, p in named if id(p) not in fusion and not any(k in n for k in no_decay)],
             "weight_decay": args.weight_decay, "lr": args.learning_rate},
            {"params": [p for n, p in named if id(p) not in fusion and any(k in n for k in no_decay)],
             "weight_decay": 0.0, "lr": args.learning_rate},
        ]
        if fusion:
            groups.append({"params": [p for _n, p in named if id(p) in fusion],
                           "weight_decay": args.weight_decay, "lr": args.fusion_lr})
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
            tot, n = 0.0, 0
            opt.zero_grad(set_to_none=True)
            it = g.prog(loader, desc=f"{condition} s{seed} ep{epoch}", disable=args.no_progress, total=len(loader))
            for step, (x, m, yb, a) in enumerate(it, start=1):
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(x.to(device), m.to(device), a.to(device))
                loss = ce(logits.float(), yb.to(device))
                scaler.scale(loss / args.grad_accum).backward()
                tot += float(loss.detach()) * len(yb)
                n += len(yb)
                if step % args.grad_accum == 0 or step == len(loader):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
                    scaler.step(opt); scaler.update(); sched.step()
                    opt.zero_grad(set_to_none=True)
            dev_logits = predict(model, "DEV")
            dm = g.metrics(ys["DEV"], dev_logits.argmax(1), len(labels))
            fnorm = (float(sum(p.detach().float().norm() ** 2 for p in model.acoustic_proj[-1].parameters()) ** 0.5)
                     if model.acoustic_proj is not None else 0.0)
            row = {"epoch": epoch, "train_loss": tot / n, **{f"DEV_{k}": v for k, v in dm.items()},
                   "fusion_out_norm": fnorm, "minutes": (time.time() - t0) / 60}
            history.append(row)
            print(json.dumps(row))
            score = dm[args.select_metric]
            if best is None or score > best["score"] + 1e-12:
                best = {"score": score, "epoch": epoch, "dev": dev_logits, "test": predict(model, "TEST")}
        np.savez_compressed(pred_file, dev_ids=np.asarray(ids["DEV"]), dev_logits=best["dev"].astype(np.float32),
                            test_ids=np.asarray(ids["TEST"]), test_logits=best["test"].astype(np.float32),
                            labels=np.asarray(labels))
        pd.DataFrame(history).to_csv(run_dir / "epoch_history.csv", index=False)
        g.write_json(marker, {"metadata": meta, "best_epoch": best["epoch"], "history": history})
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
    p.add_argument("--features", choices=["none", "timing", "prosody", "wavlm"], required=True)
    p.add_argument("--prosody-npz", default=None, help="results/<ds>_prosody_egemaps.npz (prosody / wavlm).")
    p.add_argument("--wavlm-pca", type=int, default=32)
    p.add_argument("--fusion-hidden", type=int, default=256)
    p.add_argument("--fusion-dropout", type=float, default=0.1)
    p.add_argument("--fusion-lr", type=float, default=1e-4, help="LR of the zero-initialised acoustic projection.")
    p.add_argument("--condition", default=None, help="Default: ef_<features>_h<history>.")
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
    p.add_argument("--features-only", action="store_true", help="Build and report the feature vectors, no training.")
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


if __name__ == "__main__":
    main()
