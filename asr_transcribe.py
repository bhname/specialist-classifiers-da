#!/usr/bin/env python3
"""ASR condition: Whisper transcripts on the GOLD segmentation, written as a copy of the corpus.

Every text-bearing record of the selected splits (default DEV and TEST) is cut from its own
speaker's headset channel at [start, end] (same mapping and audio cache as
extract_prosody_features.py), transcribed with Whisper, and its text field is replaced.
Everything else is unchanged: record ids, times, speakers, labels and meeting order. All other
scripts therefore run on the ASR corpus with --data-path <out-data> and produce the same
utterance ids, so gold and ASR runs can be paired utterance by utterance.

Only the words change. Segmentation stays gold, so the experiment isolates recognition errors.

Text style
  --style auto (default) applies the gold transcripts' surface conventions to the ASR text:
  lower-case when the gold text has (almost) no capitals, and no punctuation when it has
  (almost) none. Without this, a change of writing style would be confounded with
  recognition errors. Use --style whisper to keep Whisper's own casing and punctuation.
Empty output
  A record whose ASR output is empty gets --empty-text (default "..."), so the loaders keep it
  and ids stay aligned. The rate is reported.
Missing audio
  A record without a headset mapping or audio keeps its gold text (--missing gold, the
  default) or gets --empty-text (--missing empty). The count is reported. Coverage is above
  99.8% on both corpora.

Outputs
  <out-data>/*.json         corpus copy (only *.json files are written; the loaders glob them)
  <report-dir>/summary.json  WER overall, per split, short utterances, style decision, empty rate
  <report-dir>/records.csv   one row per transcribed record: gold, ASR, edits, label (if labelled)
  <report-dir>/wer_by_label.csv
Raw Whisper output is cached per meeting under --cache-dir, so the run can be resumed. Writing a
second corpus copy (e.g. --replace-splits TRAIN DEV TEST) reuses the cache.

Example
  python asr_transcribe.py --dataset icsi --data-path data/meetings_ICSI --out-data data/meetings_ICSI_asr
  python asr_transcribe.py --dataset ami --base-module experiment_ami_roberta_cascades \
      --data-path data/meetings_all --out-data data/meetings_all_asr
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import experiment_mrda_oracle_gap_diagnostics as g
import extract_prosody_features as xp
from download_headset_audio import fetch

SR = 16000
_PUNCT = re.compile(r"[^\w\s']+")
HALLUCINATIONS = {"you", "thank you", "thanks for watching", "thank you for watching", "bye"}


def norm_words(t: str) -> List[str]:
    return _PUNCT.sub(" ", str(t).lower()).split()


def edit_distance(a: List[str], b: List[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def iter_dicts(o: Any):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from iter_dicts(v)
    elif isinstance(o, list):
        for v in o:
            yield from iter_dicts(v)


# =============================================================================
# Corpus records
# =============================================================================

def field_names(ns) -> Dict[str, str]:
    return {"meet": getattr(ns, "meeting_field", None) or "meeting_id",
            "start": getattr(ns, "start_field", None) or "starttime",
            "end": getattr(ns, "end_field", None) or "endtime",
            "spk": getattr(ns, "speaker_field", None) or "speaker_id",
            "text": getattr(ns, "text_field", None) or "text",
            "id": getattr(ns, "id_field", None) or "id"}


def load_corpus(data_path: Path, F: Dict[str, str]):
    """Return (files, records). files: {path: json obj}. records: list of dicts with the ORIGINAL
    record dict (inside the json obj) under 'ref', plus meeting / key / times / speaker / gold text.
    Keys follow the scripts' id scheme: <meeting>::<record id>, the id falling back to
    <meeting>_<idx> with idx the position in the meeting's (start, end, id)-sorted record list."""
    b = g.base
    paths = [data_path] if data_path.is_file() else sorted(data_path.glob("*.json"))
    files, by_meeting = {}, defaultdict(list)
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            obj = json.load(fh)
        files[path] = obj
        originals = [d for d in iter_dicts(obj) if F["text"] in d]
        by_identity = {id(d): d for d in originals}
        by_value = defaultdict(list)
        for d in originals:
            by_value[(b.safe_str(d.get(F["id"])), b.safe_float(d.get(F["start"]), None),
                      b.safe_float(d.get(F["end"]), None), b.safe_str(d.get(F["spk"])))].append(d)
        for r in b.extract_records(obj, path):
            ref = by_identity.get(id(r))
            if ref is None:  # extract_records returned copies: find the original by value
                hits = by_value.get((b.safe_str(r.get(F["id"])), b.safe_float(r.get(F["start"]), None),
                                     b.safe_float(r.get(F["end"]), None), b.safe_str(r.get(F["spk"]))), [])
                if len(hits) != 1:
                    raise RuntimeError(f"{path.name}: cannot locate record {r.get(F['id'])!r} in the json "
                                       f"({len(hits)} candidates); the corpus copy would be wrong.")
                ref = hits[0]
            mid = b.safe_str(r.get(F["meet"])) or path.stem
            by_meeting[mid].append({"rec": r, "ref": ref, "file": path, "meeting": mid,
                                    "alt_meeting": str(r.get("meeting_id") or path.stem),
                                    "alt_speaker": str(r.get("speaker_id"))})
    records = []
    for mid, rows in by_meeting.items():
        rows.sort(key=lambda x: (b.safe_float(x["rec"].get(F["start"]), 0.0), b.safe_float(x["rec"].get(F["end"]), 0.0),
                                 b.safe_str(x["rec"].get(F["id"]), "")))
        for idx, x in enumerate(rows):
            r = x["rec"]
            x["key"] = f"{mid}::{b.safe_str(r.get(F['id']), f'{mid}_{idx}')}"
            x["start"] = b.safe_float(r.get(F["start"]), None)
            x["end"] = b.safe_float(r.get(F["end"]), None)
            x["speaker"] = b.safe_str(r.get(F["spk"]), "UNK") or "UNK"
            x["gold"] = b.safe_str(r.get(F["text"]))
            records.append(x)
    return files, records


def gold_style(texts: List[str]) -> Dict[str, Any]:
    texts = [t for t in texts if t.strip()]
    upper = float(np.mean([any(c.isupper() for c in t) for t in texts])) if texts else 0.0
    punct = float(np.mean([bool(re.search(r"[.,?!;:]", t)) for t in texts])) if texts else 0.0
    return {"share_with_capitals": upper, "share_with_punctuation": punct,
            "lowercase": upper < 0.05, "strip_punctuation": punct < 0.05}


def styled(text: str, style: Dict[str, Any], mode: str) -> str:
    t = " ".join(str(text).split())
    if mode == "auto":
        if style["lowercase"]:
            t = t.lower()
        if style["strip_punctuation"]:
            t = " ".join(_PUNCT.sub(" ", t).split())
    return t


# =============================================================================
# Whisper
# =============================================================================

class Whisper:
    def __init__(self, name: str, device: str, beams: int, max_new_tokens: int):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch
        self.device = device
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.proc = WhisperProcessor.from_pretrained(name)
        self.model = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=self.dtype).to(device).eval()
        self.beams, self.max_new = beams, max_new_tokens

    def __call__(self, segs: List[np.ndarray]) -> List[str]:
        feats = self.proc.feature_extractor(segs, sampling_rate=SR, return_tensors="pt").input_features
        with self.torch.no_grad():
            out = self.model.generate(feats.to(self.device, self.dtype), language="en", task="transcribe",
                                      num_beams=self.beams, max_new_tokens=self.max_new)
        return [t.strip() for t in self.proc.batch_decode(out, skip_special_tokens=True)]


def resample(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x.astype(np.float32)
    n = int(round(len(x) * SR / sr))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def transcribe_meeting(asr: Whisper, utts: List[dict], batch_size: int, min_dur: float) -> Tuple[Dict[str, str], List[str]]:
    """utts: {key, file, start, end}. Returns {key: raw Whisper text} and errors."""
    out, errors, chunks = {}, [], []   # chunks: (key, part index, samples)
    by_file = defaultdict(list)
    for u in utts:
        by_file[u["file"]].append(u)
    for path, us in by_file.items():
        try:
            x, sr = xp.read_audio(Path(path))
            x = resample(x, sr)
        except Exception as exc:
            errors.append(f"{Path(path).name}: {exc}"[:200])
            continue
        for u in us:
            a, b = max(0, int(u["start"] * SR)), min(len(x), int(u["end"] * SR))
            if b <= a:
                continue
            seg = x[a:b].copy()   # copy: a view would keep the whole channel in memory
            if len(seg) < int(min_dur * SR):
                seg = np.pad(seg, (0, int(min_dur * SR) - len(seg)))
            step = 30 * SR   # Whisper window; longer DA units are transcribed in 30 s pieces
            for k, i in enumerate(range(0, len(seg), step)):
                chunks.append((u["key"], k, seg[i:i + step]))
        del x
    chunks.sort(key=lambda c: len(c[2]))
    parts: Dict[str, Dict[int, str]] = defaultdict(dict)
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        for (key, k, _), text in zip(batch, asr([c[2] for c in batch])):
            parts[key][k] = text
    for key, p in parts.items():
        out[key] = " ".join(p[k] for k in sorted(p)).strip()
    return out, errors


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["ami", "icsi"], required=True)
    ap.add_argument("--data-path", type=Path, required=True, help="Gold corpus folder.")
    ap.add_argument("--out-data", type=Path, required=True, help="Corpus copy with ASR text.")
    ap.add_argument("--base-module", default=g.BASE_MODULE)
    ap.add_argument("--base-args", default="")
    ap.add_argument("--history-size", type=int, default=45)
    ap.add_argument("--replace-splits", nargs="+", default=["DEV", "TEST"], choices=["TRAIN", "DEV", "TEST"])
    ap.add_argument("--model", default="openai/whisper-large-v3",
                    help="Any HF Whisper checkpoint; openai/whisper-large-v3-turbo is about 4x faster.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--min-duration", type=float, default=0.1)
    ap.add_argument("--style", choices=["auto", "whisper"], default="auto")
    ap.add_argument("--empty-text", default="...")
    ap.add_argument("--missing", choices=["gold", "empty"], default="gold")
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "./audio_data"),
                    help="Audio cache (same layout as download_headset_audio.py / extract_prosody_features.py).")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Default: results/asr_cache/<dataset>/<model>.")
    ap.add_argument("--report-dir", type=Path, default=None, help="Default: <out-data>_report (NOT inside out-data).")
    ap.add_argument("--min-free-gb", type=float, default=8.0)
    ap.add_argument("--keep-audio", action="store_true", help="Keep headset files this run downloaded.")
    ap.add_argument("--meetings", nargs="*", default=None, help="Only these meetings (smoke test; no corpus copy).")
    ap.add_argument("--no-progress", action="store_true")
    args = ap.parse_args()

    if args.out_data.resolve() == args.data_path.resolve():
        raise SystemExit("--out-data must differ from --data-path.")
    report_dir = args.report_dir or Path(str(args.out_data).rstrip("/") + "_report")
    if report_dir.resolve().is_relative_to(args.out_data.resolve()):
        raise SystemExit("--report-dir must be outside --out-data (the loaders read every *.json there).")
    tag = args.model.replace("/", "__") + (f"_b{args.beams}" if args.beams > 1 else "")
    cache = args.cache_dir or Path("results/asr_cache") / args.dataset / tag
    cache.mkdir(parents=True, exist_ok=True)
    root = Path(args.data_root)

    # ---- gold corpus, split membership, labels ------------------------------------------------
    splits, labels, ns = g.load_examples(args.data_path, args.history_size, args.no_progress, shlex.split(args.base_args))
    split_of = {e.meeting_id: s for s, rows in splits.items() for e in rows}
    label_of = {e.unique_id: e.label for rows in splits.values() for e in rows}
    F = field_names(ns)
    files, records = load_corpus(args.data_path, F)
    keys = [r["key"] for r in records]
    if len(keys) != len(set(keys)):
        dup = [k for k, c in Counter(keys).items() if c > 1][:3]
        raise SystemExit(f"Duplicate record keys (e.g. {dup}); cannot map transcripts back.")
    todo_meetings = {m for m, s in split_of.items() if s in args.replace_splits}
    if args.meetings:
        todo_meetings &= set(args.meetings)
    chosen = [r for r in records if r["meeting"] in todo_meetings and r["gold"].strip()]
    style = gold_style([r["gold"] for r in chosen])
    print(f"{args.dataset}: {len(todo_meetings)} meetings in {args.replace_splits}, {len(chosen)} text records; "
          f"gold style: capitals {style['share_with_capitals']:.1%}, punctuation {style['share_with_punctuation']:.1%}"
          f" -> lowercase={style['lowercase']}, strip_punctuation={style['strip_punctuation']} (style={args.style})")

    # ---- speaker -> headset audio ---------------------------------------------------------------
    spk_map = xp.ami_map(ns, root) if args.dataset == "ami" else xp.icsi_map(ns, root)
    by_meeting: Dict[str, List[dict]] = defaultdict(list)
    no_audio = []
    for r in chosen:
        loc = spk_map.get((r["meeting"], r["speaker"])) or spk_map.get((r["alt_meeting"], r["alt_speaker"]))
        if loc is None and args.dataset == "ami":
            loc = xp.ami_fallback(r["meeting"], r["speaker"], root)
        if loc is None or r["start"] is None or r["end"] is None or r["end"] <= r["start"]:
            no_audio.append(r["key"])
            continue
        by_meeting[r["meeting"]].append({"key": r["key"], "file": str(loc[0]), "url": loc[1],
                                         "start": r["start"], "end": r["end"]})
    print(f"{sum(map(len, by_meeting.values()))} records with audio, {len(no_audio)} without "
          f"(missing -> {args.missing})")

    # ---- transcription (resumable; next meeting's audio prefetched while the GPU works) -------
    todo = [m for m in sorted(by_meeting) if not (cache / f"{m}.json").exists()]
    print(f"{len(by_meeting) - len(todo)} meetings cached under {cache}, {len(todo)} to transcribe with {args.model}")

    def download(m: str) -> List[Path]:
        got = []
        for f, url in {u["file"]: u["url"] for u in by_meeting[m]}.items():
            p = Path(f)
            if p.exists() and p.stat().st_size > 0:
                continue
            anc = p.parent
            while not anc.exists():
                anc = anc.parent
            if shutil.disk_usage(anc).free / 1e9 < args.min_free_gb:
                print(f"  {m}: skipped {p.name} (< {args.min_free_gb} GB free)")
                continue
            status, _ = fetch(url, p, 4, 300)
            if status == "ok":
                got.append(p)
        return got

    if todo:
        asr = Whisper(args.model, args.device, args.beams, args.max_new_tokens)
        pool = ThreadPoolExecutor(max_workers=1)
        nxt = pool.submit(download, todo[0])
        t0 = time.time()
        for i, m in enumerate(todo):
            downloaded = nxt.result()
            if i + 1 < len(todo):
                nxt = pool.submit(download, todo[i + 1])
            texts, errors = transcribe_meeting(asr, by_meeting[m], args.batch_size, args.min_duration)
            (cache / f"{m}.json").write_text(json.dumps({"texts": texts, "errors": errors}, ensure_ascii=False))
            if not args.keep_audio:
                for p in downloaded:
                    try:
                        p.unlink()
                    except OSError:
                        pass
            el = (time.time() - t0) / 60
            print(f"[{i + 1}/{len(todo)}] {m}: {len(texts)}/{len(by_meeting[m])} transcribed"
                  f"{'  (' + '; '.join(errors[:2]) + ')' if errors else ''}  [{el:.1f} min]", flush=True)
        pool.shutdown()

    raw: Dict[str, str] = {}
    for m in by_meeting:
        f = cache / f"{m}.json"
        if f.exists():
            raw.update(json.loads(f.read_text())["texts"])

    # ---- replace text, report ------------------------------------------------------------------
    rows, n_empty, n_missing = [], 0, 0
    for r in chosen:
        if r["key"] in raw:
            asr_text = styled(raw[r["key"]], style, args.style)
            if not asr_text.strip() or not norm_words(asr_text):
                asr_text, n_empty = args.empty_text, n_empty + 1
            source = "asr"
        else:
            n_missing += 1
            asr_text, source = (r["gold"], "gold") if args.missing == "gold" else (args.empty_text, "empty")
        ref_w, hyp_w = norm_words(r["gold"]), norm_words(asr_text)
        rows.append({"key": r["key"], "meeting": r["meeting"], "split": split_of.get(r["meeting"]),
                     "label": label_of.get(r["key"]), "source": source, "gold": r["gold"], "asr": asr_text,
                     "whisper_raw": raw.get(r["key"], ""), "ref_words": len(ref_w),
                     "edits": edit_distance(ref_w, hyp_w), "exact": ref_w == hyp_w,
                     "hallucination_phrase": " ".join(hyp_w) in HALLUCINATIONS and " ".join(ref_w) not in HALLUCINATIONS})
        if not args.meetings:
            r["ref"][F["text"]] = asr_text
    df = pd.DataFrame(rows)
    report_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(report_dir / "records.csv", index=False)

    def wer(d: pd.DataFrame) -> Dict[str, float]:
        d = d[d.source == "asr"]
        return {"n": int(len(d)), "wer": float(d.edits.sum() / max(1, d.ref_words.sum())),
                "exact_match": float(d.exact.mean()) if len(d) else float("nan")}

    short = df.ref_words <= 3
    summary = {"model": args.model, "beams": args.beams, "dataset": args.dataset, "replace_splits": args.replace_splits,
               "style_mode": args.style, "gold_style": style, "records": int(len(df)),
               "empty_asr_output": int(n_empty), "missing_audio_or_transcript": int(n_missing),
               "missing_policy": args.missing, "hallucination_phrase_rate": float(df.hallucination_phrase.mean()) if len(df) else 0.0,
               "overall": wer(df), "short_le3_words": wer(df[short]), "long_gt3_words": wer(df[~short]),
               "labelled_records_joined": int(df.label.notna().sum()),
               "by_split": {s: wer(df[df.split == s]) for s in sorted(df.split.dropna().unique())}}
    lab = df[df.label.notna() & (df.source == "asr")]
    if len(lab):
        bl = lab.groupby("label").apply(lambda d: pd.Series({"n": len(d), "wer": d.edits.sum() / max(1, d.ref_words.sum()),
                                                             "exact_match": d.exact.mean()}))
        bl.sort_values("n", ascending=False).to_csv(report_dir / "wer_by_label.csv")
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("overall", "short_le3_words", "long_gt3_words", "by_split",
                                              "empty_asr_output", "missing_audio_or_transcript",
                                              "hallucination_phrase_rate")}, indent=2))
    print("Examples (gold -> ASR):")
    for _, r in df[df.source == "asr"].sample(min(12, int((df.source == "asr").sum())), random_state=0).iterrows():
        print(f"  {r.gold[:70]!r} -> {r.asr[:70]!r}")
    if args.meetings:
        print("Smoke test (--meetings): no corpus copy written.")
        return

    # ---- write the corpus copy and verify it loads with identical ids / labels ----------------
    args.out_data.mkdir(parents=True, exist_ok=True)
    for path, obj in files.items():
        dest = args.out_data / path.name
        with dest.open("w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False)
    new_splits, new_labels, _ = g.load_examples(args.out_data, args.history_size, True, shlex.split(args.base_args))
    for s in splits:
        a = [(e.unique_id, e.label) for e in splits[s]]
        b = [(e.unique_id, e.label) for e in new_splits[s]]
        if a != b:
            raise SystemExit(f"VERIFY FAILED: {s} ids/labels differ between gold and ASR corpus "
                             f"({len(a)} vs {len(b)} examples). Do not use {args.out_data}.")
    changed = {s: float(np.mean([g_.text != n_.text for g_, n_ in zip(splits[s], new_splits[s])]))
               if hasattr(splits[s][0], "text") else None for s in splits}
    print(f"Verified: same ids and labels in every split. Share of examples with changed text: {changed}")
    summary["changed_text_share"] = changed
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {args.out_data} and {report_dir}")


if __name__ == "__main__":
    main()
