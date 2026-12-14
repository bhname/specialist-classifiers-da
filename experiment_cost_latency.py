#!/usr/bin/env python3
"""Inference cost of the system components: text model(s), acoustic features, late-fusion agent.

Measures, on the TEST utterances of one corpus:
  text model   RoBERTa-large checkpoint (history 45 / 512 tokens): parameters, tokenisation time,
               GPU throughput (batch --batch-size) and single-utterance latency (batch 1)
  eGeMAPS      openSMILE eGeMAPSv02 functionals per utterance (CPU, one process), on synthetic audio
               with the REAL duration distribution of the target utterances
  WavLM        optional (--wavlm): WavLM-base-plus embedding per target utterance (GPU)
  agent        read from experiment_timing_agent.py's agent_costs.csv (--agent-costs): fit time,
               trees / nodes, CPU predict time per utterance
and combines them into a per-utterance cost table for: Stage 1, seed ensemble (k text models),
ensemble + prosody agent (acoustic features and agent run only on target utterances).

Example
  python experiment_cost_latency.py --data-path data/meetings_ICSI \
      --checkpoint results/mrda_history_ablation/roberta-large/seed_42/context45/best_model \
      --agent-costs results/mrda_asr/ablation_gold/agent_costs.csv --ensemble-size 3 --output results/mrda_cost.csv
"""
from __future__ import annotations

import argparse
import shlex
import time
from pathlib import Path

import numpy as np
import pandas as pd

import experiment_mrda_oracle_gap_diagnostics as g
import experiment_oracle_gap_attribution as att


def timed(fn, repeats: int = 1) -> float:
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - t0) / repeats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-path", type=Path, required=True)
    ap.add_argument("--base-module", default=g.BASE_MODULE)
    ap.add_argument("--base-args", default="")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--history-size", type=int, default=45)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--n-utterances", type=int, default=2000, help="TEST utterances timed for the text model.")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--latency-n", type=int, default=200, help="Utterances timed at batch size 1.")
    ap.add_argument("--fp16", action="store_true", help="Text model under fp16 autocast (default fp32, as exported).")
    ap.add_argument("--short-words", type=int, default=3)
    ap.add_argument("--egemaps-n", type=int, default=500)
    ap.add_argument("--wavlm", action="store_true")
    ap.add_argument("--wavlm-model", default="microsoft/wavlm-base-plus")
    ap.add_argument("--agent-costs", type=Path, default=None)
    ap.add_argument("--agent", default="prosody_agent")
    ap.add_argument("--ensemble-size", type=int, default=3, help="Text models in the seed ensemble (incl. Stage 1).")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    splits, labels, _ns = g.load_examples(args.data_path, args.history_size, True, shlex.split(args.base_args))
    test = splits["TEST"]
    texts = [e.input_text for e in test]
    short = np.asarray([len(att.text_of(e).split()) <= args.short_words for e in test])
    dur = []
    for e in test:
        s, t = att.times_of(e)
        dur.append(t - s if (s is not None and t is not None and t > s) else np.nan)
    dur = np.asarray(dur, float)
    target_share = float(short.mean())
    print(f"TEST: {len(test)} utterances; short (<= {args.short_words} words, ~ agent target) {target_share:.1%}; "
          f"median duration short {np.nanmedian(dur[short]):.2f} s, all {np.nanmedian(dur):.2f} s")

    # ---- text model ------------------------------------------------------------------------
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True)
    tok.truncation_side = "left"
    model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint).to(dev).eval()
    n_params = sum(p.numel() for p in model.parameters())
    idx = rng.choice(len(texts), size=min(args.n_utterances, len(texts)), replace=False)
    sample = [texts[i] for i in idx]
    t_tok = timed(lambda: tok(sample, truncation=True, max_length=args.max_length))
    enc = tok(sample, truncation=True, max_length=args.max_length)["input_ids"]
    mean_tokens = float(np.mean([len(x) for x in enc]))

    def run(batch_ids):
        w = max(len(x) for x in batch_ids)
        x = torch.full((len(batch_ids), w), tok.pad_token_id, dtype=torch.long)
        m = torch.zeros_like(x)
        for i, ids in enumerate(batch_ids):
            x[i, :len(ids)] = torch.tensor(ids)
            m[i, :len(ids)] = 1
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=args.fp16 and dev.type == "cuda"):
            model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits.float().cpu()

    run(enc[:args.batch_size])  # warm-up
    if dev.type == "cuda":
        torch.cuda.synchronize()
    order = np.argsort([len(x) for x in enc])   # length-sorted batches, as in the export
    batches = [[enc[i] for i in order[k:k + args.batch_size]] for k in range(0, len(enc), args.batch_size)]
    t0 = time.perf_counter()
    for b in batches:
        run(b)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    thr = (time.perf_counter() - t0) / len(enc) * 1000
    lat = []
    for ids in enc[:args.latency_n]:
        t1 = time.perf_counter()
        run([ids])
        if dev.type == "cuda":
            torch.cuda.synchronize()
        lat.append((time.perf_counter() - t1) * 1000)
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    rows += [{"component": "text model (RoBERTa-large h45)", "metric": "parameters (M)", "value": n_params / 1e6},
             {"component": "text model (RoBERTa-large h45)", "metric": "mean input tokens", "value": mean_tokens},
             {"component": "text model (RoBERTa-large h45)", "metric": "tokenise ms/utt (CPU)", "value": t_tok / len(sample) * 1000},
             {"component": "text model (RoBERTa-large h45)", "metric": f"GPU throughput ms/utt (batch {args.batch_size}, {gpu})", "value": thr},
             {"component": "text model (RoBERTa-large h45)", "metric": "GPU latency ms/utt (batch 1, median)", "value": float(np.median(lat))}]
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ---- eGeMAPS on synthetic audio with the real short-utterance durations -------------------
    import opensmile
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
    dpool = dur[short & np.isfinite(dur)]
    ds = np.clip(rng.choice(dpool, size=min(args.egemaps_n, len(dpool)), replace=True), 0.1, 30)
    segs = [(rng.standard_normal(int(d * 16000)) * 0.05).astype(np.float32) for d in ds]
    smile.process_signal(segs[0], 16000)
    t_e = timed(lambda: [smile.process_signal(sg, 16000) for sg in segs]) / len(segs) * 1000
    rows.append({"component": "eGeMAPS (openSMILE, CPU, 1 process)", "metric": "ms/target utterance", "value": t_e})

    if args.wavlm:
        from transformers import AutoFeatureExtractor, WavLMModel
        fe = AutoFeatureExtractor.from_pretrained(args.wavlm_model)
        wm = WavLMModel.from_pretrained(args.wavlm_model).to(dev).eval()
        if dev.type == "cuda":
            wm = wm.half()

        def wl(sg):
            x = torch.from_numpy(sg)[None].to(dev, dtype=next(wm.parameters()).dtype)
            with torch.no_grad():
                wm(input_values=x, output_hidden_states=True)

        wl(segs[0])
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_w = timed(lambda: [wl(sg) for sg in segs]) / len(segs) * 1000
        rows.append({"component": "WavLM-base-plus (GPU, batch 1)", "metric": "ms/target utterance", "value": t_w})
        rows.append({"component": "WavLM-base-plus (GPU, batch 1)", "metric": "parameters (M)",
                     "value": sum(p.numel() for p in wm.parameters()) / 1e6})

    # ---- agent (from experiment_timing_agent.py) ------------------------------------------------
    t_agent = None
    if args.agent_costs and args.agent_costs.exists():
        ac = pd.read_csv(args.agent_costs)
        for _, r in ac.iterrows():
            rows += [{"component": f"agent: {r.agent}", "metric": "fit seconds (all agent seeds, CPU)", "value": r.fit_seconds},
                     {"component": f"agent: {r.agent}", "metric": "trees / nodes", "value": f"{r.trees} / {r.nodes}"},
                     {"component": f"agent: {r.agent}", "metric": "predict ms/target utterance (CPU)", "value": r.predict_ms_per_utterance}]
        hit = ac[ac.agent == args.agent]
        if len(hit):
            t_agent = float(hit.predict_ms_per_utterance.iloc[0])

    # ---- per-utterance system cost --------------------------------------------------------------
    text_ms = thr + t_tok / len(sample) * 1000
    sys_rows = [{"system": "Stage 1 (1 text model)", "ms_per_utterance": text_ms},
                {"system": f"seed ensemble ({args.ensemble_size} text models)", "ms_per_utterance": args.ensemble_size * text_ms}]
    if t_agent is not None:
        extra = target_share * (t_e + t_agent)
        sys_rows.append({"system": f"ensemble + {args.agent} (target share {target_share:.0%})",
                         "ms_per_utterance": args.ensemble_size * text_ms + extra})
        sys_rows.append({"system": "  of which agent + eGeMAPS", "ms_per_utterance": extra})
    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    pd.DataFrame(sys_rows).to_csv(args.output.with_name(args.output.stem + "_systems.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\n=== Components ===")
    print(out.to_string(index=False))
    print("\n=== Per-utterance cost (text: GPU throughput + tokenisation; agent and eGeMAPS: CPU, target utterances only) ===")
    print(pd.DataFrame(sys_rows).round(3).to_string(index=False))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
