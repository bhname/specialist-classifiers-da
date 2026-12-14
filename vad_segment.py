#!/usr/bin/env python3
"""Automatic speech-activity boundaries (Silero VAD) for every utterance: a corpus copy with VAD times.

Reviewer 2: "the ASR condition uses manual utterance boundaries and individual headset channels; the timing
features come from these boundaries. Please evaluate with automatic voice activity detection."

Silero VAD is run on every speaker's own headset channel (the same speaker -> file mapping and audio cache as
extract_prosody_features.py). Cross-talk that leaks into a headset is detected as speech, exactly as in a
deployed system, so boundaries and overlap estimates become noisy. The DA units and their labels are kept
(they are needed for scoring); ONLY their start / end times are replaced:

  --mode refine   boundaries snapped to the detected speech inside [start - tol, end + tol]:
                  start = first speech onset, end = last speech offset in that window          (mild)
  --mode segment  the unit takes the times of the VAD segment (pause-delimited speech region) on its
                  speaker's channel that overlaps it most; several DA units in one region share its times;
                  a unit with no overlapping region takes the nearest region within tol            (strict)
  A unit with no detected speech within tol keeps its manual times (counted and reported as "missed").

Everything downstream is recomputed from the new times by the unchanged scripts: the 14 timing features
(experiment_timing_agent.py reads the corpus times of ALL speakers), and the eGeMAPS / speaker-normalised
features (extract_prosody_features.py --cache-name <new>). Record ids are written explicitly (frozen in the
manual order), so utterance ids, labels and text-model logits stay aligned; this is verified after writing.

Outputs
  <out-data>/*.json                corpus copy with VAD times
  <out-data>_report/summary.json   missed rate, boundary shifts, shared segments, overlap rate manual vs VAD
  <out-data>_report/records.csv    per record: manual and VAD times
  <vad-cache>/<meeting>.json       speech regions per headset file (reused by later runs / other source corpora)

Example
  python vad_segment.py --dataset ami --base-module experiment_ami_roberta_cascades \
      --data-path data/meetings_all --out-data data/meetings_all_vad_refine --mode refine
  # same times on the ASR text copy (VAD cache reused):
  python vad_segment.py --dataset ami --base-module experiment_ami_roberta_cascades \
      --data-path data/meetings_all_asr --out-data data/meetings_all_asr_vad_refine --mode refine
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import shlex
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import experiment_mrda_oracle_gap_diagnostics as g
import extract_prosody_features as xp
from asr_transcribe import field_names, load_corpus
from download_headset_audio import fetch

SR = 16000
_MODEL = None


# =============================================================================
# VAD worker
# =============================================================================

def _resample(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x.astype(np.float32)
    n = int(round(len(x) * SR / sr))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def vad_meeting(job) -> Tuple[str, int, str]:
    """Speech regions [[start, end], ...] in seconds for every headset file of one meeting."""
    meeting, files, cache_file, p, min_free_gb, delete_downloaded = job
    global _MODEL
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad
    torch.set_num_threads(1)
    if _MODEL is None:
        _MODEL = load_silero_vad()
    out, errors, downloaded = {}, [], []
    for f, url in files.items():
        path = Path(f)
        if not (path.exists() and path.stat().st_size > 0):
            anc = path.parent
            while not anc.exists():
                anc = anc.parent
            if shutil.disk_usage(anc).free / 1e9 < min_free_gb:
                errors.append(f"skipped {path.name}: < {min_free_gb} GB free")
                continue
            status, _ = fetch(url, path, 4, 300)
            if status not in ("ok", "exists"):
                errors.append(f"{path.name}: {status}")
                continue
            downloaded.append(path)
        try:
            x, sr = xp.read_audio(path)
            x = _resample(x, sr)
            ts = get_speech_timestamps(torch.from_numpy(x), _MODEL, sampling_rate=SR, threshold=p["threshold"],
                                       min_speech_duration_ms=p["min_speech_ms"],
                                       min_silence_duration_ms=p["min_silence_ms"],
                                       speech_pad_ms=p["speech_pad_ms"], return_seconds=False)
            out[path.name] = [[round(t["start"] / SR, 3), round(t["end"] / SR, 3)] for t in ts]
        except Exception as exc:
            errors.append(f"{path.name}: {type(exc).__name__}: {exc}"[:200])
        finally:
            x = None
    if delete_downloaded:
        for path in downloaded:
            try:
                path.unlink()
            except OSError:
                pass
    Path(cache_file).write_text(json.dumps({"regions": out, "errors": errors, "params": p}))
    return meeting, sum(len(v) for v in out.values()), "; ".join(errors[:3])


# =============================================================================
# Boundary assignment
# =============================================================================

def refine(s: float, e: float, V: List[List[float]], starts: List[float], tol: float) -> Optional[Tuple[float, float]]:
    lo, hi = s - tol, e + tol
    k = max(0, bisect.bisect_left(starts, lo) - 1)
    hits = []
    while k < len(V) and V[k][0] < hi:
        a, b = V[k]
        if b > lo:
            hits.append((max(a, lo), min(b, hi)))
        k += 1
    if not hits:
        return None
    return min(h[0] for h in hits), max(h[1] for h in hits)


def segment(s: float, e: float, V: List[List[float]], starts: List[float], tol: float) -> Optional[Tuple[float, float]]:
    k = max(0, bisect.bisect_left(starts, s - tol) - 1)
    best, best_ov, near, near_gap = None, 0.0, None, tol + 1e-9
    while k < len(V) and V[k][0] < e + tol:
        a, b = V[k]
        ov = min(b, e) - max(a, s)
        if ov > best_ov:
            best, best_ov = (a, b), ov
        gap = max(a - e, s - b, 0.0)
        if ov <= 0 and gap <= near_gap:
            near, near_gap = (a, b), gap
        k += 1
    return best if best is not None else near


def overlap_rate(df: pd.DataFrame, s_col: str, e_col: str) -> float:
    """Share of units that overlap a unit of another speaker (per meeting sweep)."""
    hit = 0
    for _, d in df.groupby("meeting"):
        d = d.sort_values(s_col)
        S, E, P = d[s_col].to_numpy(), d[e_col].to_numpy(), d["speaker"].to_numpy()
        for i in range(len(d)):
            j = np.searchsorted(S, E[i])            # units starting before my end
            hit += bool(np.any((E[:j] > S[i]) & (P[:j] != P[i])))   # own row excluded by speaker test
    return hit / max(1, len(df))


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["ami", "icsi"], required=True)
    ap.add_argument("--data-path", type=Path, required=True, help="Source corpus (gold or ASR text).")
    ap.add_argument("--out-data", type=Path, required=True)
    ap.add_argument("--base-module", default=g.BASE_MODULE)
    ap.add_argument("--base-args", default="")
    ap.add_argument("--history-size", type=int, default=45)
    ap.add_argument("--mode", choices=["refine", "segment"], required=True)
    ap.add_argument("--tolerance", type=float, default=0.5, help="Seconds around the manual unit (both modes).")
    ap.add_argument("--threshold", type=float, default=0.5, help="Silero speech probability threshold.")
    ap.add_argument("--min-speech-ms", type=int, default=100, help="Shorter detections are dropped (backchannels ~200 ms).")
    ap.add_argument("--min-silence-ms", type=int, default=200, help="Pause that ends a speech region.")
    ap.add_argument("--speech-pad-ms", type=int, default=30)
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "./audio_data"))
    ap.add_argument("--vad-cache", type=Path, default=None, help="Default: results/vad_cache/<dataset>/<params>.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-free-gb", type=float, default=8.0)
    ap.add_argument("--keep-audio", action="store_true")
    ap.add_argument("--meetings", nargs="*", default=None, help="Only these meetings (smoke test; no corpus copy).")
    args = ap.parse_args()
    if args.out_data.resolve() == args.data_path.resolve():
        raise SystemExit("--out-data must differ from --data-path.")
    report_dir = Path(str(args.out_data).rstrip("/") + "_report")
    params = {"threshold": args.threshold, "min_speech_ms": args.min_speech_ms,
              "min_silence_ms": args.min_silence_ms, "speech_pad_ms": args.speech_pad_ms}
    tag = f"th{args.threshold}_sp{args.min_speech_ms}_si{args.min_silence_ms}_pad{args.speech_pad_ms}"
    cache = args.vad_cache or Path("results/vad_cache") / args.dataset / tag
    cache.mkdir(parents=True, exist_ok=True)
    root = Path(args.data_root)

    splits, _labels, ns = g.load_examples(args.data_path, args.history_size, True, shlex.split(args.base_args))
    split_of = {e.meeting_id: s for s, rows in splits.items() for e in rows}
    F = field_names(ns)
    files, records = load_corpus(args.data_path, F)
    spk_map = xp.ami_map(ns, root) if args.dataset == "ami" else xp.icsi_map(ns, root)

    # ---- speaker channel of every record ----------------------------------------------------------
    loc_of: Dict[str, Tuple[Path, str]] = {}
    by_meeting_files: Dict[str, Dict[str, str]] = defaultdict(dict)
    for r in records:
        if args.meetings and r["meeting"] not in set(args.meetings):
            continue
        loc = spk_map.get((r["meeting"], r["speaker"])) or spk_map.get((r["alt_meeting"], r["alt_speaker"]))
        if loc is None and args.dataset == "ami":
            loc = xp.ami_fallback(r["meeting"], r["speaker"], root)
        if loc is not None:
            loc_of[r["key"]] = loc
            by_meeting_files[r["meeting"]][str(loc[0])] = loc[1]

    # ---- VAD (cached per meeting) -----------------------------------------------------------------
    todo = [m for m in sorted(by_meeting_files) if not (cache / f"{m}.json").exists()]
    print(f"{args.dataset}: {len(by_meeting_files)} meetings with audio; {len(by_meeting_files) - len(todo)} cached "
          f"under {cache}; {len(todo)} to process with Silero VAD {params}")
    if todo:
        jobs = [(m, by_meeting_files[m], str(cache / f"{m}.json"), params, args.min_free_gb, not args.keep_audio)
                for m in todo]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(vad_meeting, j) for j in jobs]
            for i, f in enumerate(as_completed(futs), 1):
                m, n, err = f.result()
                print(f"[{i}/{len(jobs)}] {m}: {n} speech regions" + (f"  ({err})" if err else ""), flush=True)
    regions: Dict[Tuple[str, str], List[List[float]]] = {}
    for m in by_meeting_files:
        f = cache / f"{m}.json"
        if f.exists():
            for name, V in json.loads(f.read_text())["regions"].items():
                regions[(m, name)] = sorted(V)

    # ---- new times ---------------------------------------------------------------------------------
    assign = refine if args.mode == "refine" else segment
    starts_of = {k: [v[0] for v in V] for k, V in regions.items()}
    rows = []
    for r in records:
        if args.meetings and r["meeting"] not in set(args.meetings):
            continue
        s, e = r["start"], r["end"]
        row = {"key": r["key"], "meeting": r["meeting"], "split": split_of.get(r["meeting"]), "speaker": r["speaker"],
               "start": s, "end": e, "vad_start": s, "vad_end": e, "status": "no_times"}
        if s is not None and e is not None and e >= s:
            loc = loc_of.get(r["key"])
            k = (r["meeting"], Path(loc[0]).name) if loc else None
            if k is None or k not in regions:
                row["status"] = "no_audio"
            else:
                hit = assign(s, e, regions[k], starts_of[k], args.tolerance)
                if hit is None:
                    row["status"] = "missed"
                else:
                    a, b = hit
                    if b - a < 0.01:
                        b = a + 0.01
                    row.update(vad_start=round(float(a), 3), vad_end=round(float(b), 3), status="vad")
        rows.append(row)
        if row["status"] == "vad" and not args.meetings:
            r["ref"][F["start"]], r["ref"][F["end"]] = row["vad_start"], row["vad_end"]
        if not args.meetings and not str(r["ref"].get(F["id"]) or "").strip():
            r["ref"][F["id"]] = r["key"].split("::", 1)[1]     # freeze the id (manual-order fallback)
    df = pd.DataFrame(rows)
    report_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(report_dir / "records.csv", index=False)

    v = df[df.status == "vad"]
    shared = (v.groupby(["meeting", "speaker", "vad_start", "vad_end"]).key.transform("count") > 1).mean() if len(v) else 0.0
    timed = df[df.status != "no_times"]
    summary = {"mode": args.mode, "tolerance": args.tolerance, "vad": params, "records": int(len(df)),
               "status": df.status.value_counts().to_dict(),
               "missed_rate_of_timed": float((timed.status == "missed").mean()) if len(timed) else None,
               "abs_start_shift_median_s": float((v.vad_start - v.start).abs().median()) if len(v) else None,
               "abs_end_shift_median_s": float((v.vad_end - v.end).abs().median()) if len(v) else None,
               "abs_start_shift_p90_s": float((v.vad_start - v.start).abs().quantile(0.9)) if len(v) else None,
               "duration_ratio_median": float(((v.vad_end - v.vad_start) / (v.end - v.start).clip(lower=0.01)).median()) if len(v) else None,
               "share_units_sharing_a_vad_region": float(shared),
               "overlap_rate_manual": overlap_rate(timed, "start", "end"),
               "overlap_rate_vad": overlap_rate(timed, "vad_start", "vad_end")}
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if args.meetings:
        print("Smoke test (--meetings): no corpus copy written.")
        return

    # ---- write and verify ----------------------------------------------------------------------------
    args.out_data.mkdir(parents=True, exist_ok=True)
    for path, obj in files.items():
        with (args.out_data / path.name).open("w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False)
    new_splits, _, _ = g.load_examples(args.out_data, args.history_size, True, shlex.split(args.base_args))
    for s in splits:
        a = sorted((e.unique_id, e.label) for e in splits[s])
        b = sorted((e.unique_id, e.label) for e in new_splits[s])
        if a != b:
            raise SystemExit(f"VERIFY FAILED: {s} ids/labels differ between {args.data_path} and {args.out_data} "
                             f"({len(a)} vs {len(b)} examples). Do not use {args.out_data}.")
    print(f"Verified: same utterance ids and labels in every split. Saved {args.out_data} and {report_dir}")


if __name__ == "__main__":
    main()
