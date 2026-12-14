#!/usr/bin/env python3
"""Streaming per-utterance prosody features (eGeMAPS) from individual headset audio.

For each meeting: make sure the speakers' headset files are on disk (download them if missing),
cut every labelled utterance from its own speaker's headset at [start, end], compute the 88
eGeMAPSv02 functionals (openSMILE) plus causal speaker-normalised versions of a few key
features, save the meeting's features, then delete the audio this run downloaded. Peak extra
disk is one meeting (~0.3 GB AMI, ~1 GB ICSI), so it fits on a nearly full /home.

Causality: the utterance's own audio up to its end time, and speaker statistics from that
speaker's EARLIER utterances only (expanding mean/std) - nothing from the future.

Speaker -> headset file
  AMI   the record's own audio_path (<meeting>.Headset-<k>.wav), else speaker letter A->0, B->1, ...
  ICSI  the Channel attribute of the speaker's <Participant> entry in the ICSI MRT transcripts
        (ICSI_original_transcripts.zip, downloaded automatically)

Output: --out NPZ with ids (<meeting>::<record>, matching the other scripts), X [n, d], names,
and a CSV coverage report. Resumable: finished meetings are cached under <data-root>/prosody_cache.

Example
  python extract_prosody_features.py --dataset ami --base-module experiment_ami_roberta_cascades \
      --data-path data/meetings_all --out results/ami_prosody_egemaps.npz
  python extract_prosody_features.py --dataset icsi --data-path data/meetings_ICSI \
      --out results/mrda_prosody_egemaps.npz
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import experiment_mrda_oracle_gap_diagnostics as g
import experiment_oracle_gap_attribution as att
from download_headset_audio import BASE, fetch

NORM_KEYS = ("F0semitoneFrom27.5Hz_sma3nz_amean", "F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
             "loudness_sma3_amean", "loudness_sma3_stddevNorm", "HNRdBACF_sma3nz_amean",
             "VoicedSegmentsPerSec", "MeanVoicedSegmentLengthSec")
_PART = re.compile(r"<Participant\b([^>]*)/?>", re.I)
_ATTR = re.compile(r'(\w+)\s*=\s*"([^"]*)"')


# =============================================================================
# Speaker -> audio file
# =============================================================================

def ami_map(ns, data_root: Path) -> Dict[Tuple[str, str], Tuple[Path, str]]:
    """(meeting, speaker) -> (local wav, url), from the records' audio_path."""
    votes: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    data_path = Path(ns.data_path)
    for f in sorted(data_path.glob("*.json")) if data_path.is_dir() else [data_path]:
        with open(f, encoding="utf-8") as fh:
            obj = json.load(fh)
        recs = g.base.extract_records(obj, f) if hasattr(g.base, "extract_records") else obj
        for r in recs:
            ap = r.get("audio_path")
            if ap:
                votes[(str(r.get("meeting_id") or f.stem), str(r.get("speaker_id")))][Path(ap).name] += 1
    out = {}
    for (m, spk), c in votes.items():
        name = c.most_common(1)[0][0]
        out[(m, spk)] = (data_root / "AMI" / m / "audio" / name, f"{BASE}/AMICorpusMirror/amicorpus/{m}/audio/{name}")
    return out


def ami_fallback(m: str, spk: str, data_root: Path) -> Optional[Tuple[Path, str]]:
    if len(spk) == 1 and spk.isalpha():
        k = ord(spk.upper()) - ord("A")
        name = f"{m}.Headset-{k}.wav"
        return data_root / "AMI" / m / "audio" / name, f"{BASE}/AMICorpusMirror/amicorpus/{m}/audio/{name}"
    return None


def icsi_map(ns, data_root: Path) -> Dict[Tuple[str, str], Tuple[Path, str]]:
    """(meeting, speaker letter) -> (local .sph, url).

    1) the record's own 'channel' field (e.g. "c3" -> chan3);
    2) else its 'participant_id' (e.g. "me011") looked up in the MRT <Participant Name Channel>."""
    mrt_chan: Dict[Tuple[str, str], str] = {}
    votes: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    pid_votes: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    data_path = Path(ns.data_path)
    for f in sorted(data_path.glob("*.json")) if data_path.is_dir() else [data_path]:
        with open(f, encoding="utf-8") as fh:
            obj = json.load(fh)
        recs = g.base.extract_records(obj, f) if hasattr(g.base, "extract_records") else obj
        for r in recs:
            key = (str(r.get("meeting_id") or f.stem), str(r.get("speaker_id")))
            ch = str(r.get("channel") or "").strip()
            if re.fullmatch(r"c[0-9A-Fa-f]", ch):
                votes[key]["chan" + ch[1:].upper()] += 1
            elif re.fullmatch(r"chan[0-9A-Fa-f]", ch):
                votes[key]["chan" + ch[4:].upper()] += 1
            if r.get("participant_id"):
                pid_votes[key][str(r["participant_id"])] += 1
    missing = [k for k in pid_votes if k not in votes]
    if missing or not votes:
        zpath = data_root / "ICSI" / "ICSI_original_transcripts.zip"
        xdir = data_root / "ICSI" / "ICSI_original_transcripts"
        if not xdir.exists():
            fetch(f"{BASE}/ICSICorpusAnnotations/ICSI_original_transcripts.zip", zpath, 4, 120)
            if zpath.exists():
                with zipfile.ZipFile(zpath) as z:
                    z.extractall(xdir)
        for mrt in xdir.rglob("*.mrt") if xdir.exists() else []:
            for attrs in _PART.findall(mrt.read_text(encoding="utf-8", errors="ignore")):
                a = dict(_ATTR.findall(attrs))
                if a.get("Name") and a.get("Channel"):
                    mrt_chan[(mrt.stem, a["Name"])] = a["Channel"]
    out = {}
    for key in set(votes) | set(pid_votes):
        m, _spk = key
        chan = votes[key].most_common(1)[0][0] if votes.get(key) else None
        if chan is None and pid_votes.get(key):
            chan = mrt_chan.get((m, pid_votes[key].most_common(1)[0][0]))
        if chan:
            out[key] = (data_root / "ICSI" / m / f"{chan}.sph", f"{BASE}/ICSIsignals/SPH/{m}/{chan}.sph")
    if not out:
        raise RuntimeError("No ICSI speaker->channel mapping (records lack 'channel'/'participant_id' and no MRT match).")
    return out


# =============================================================================
# Audio + features (worker)
# =============================================================================

def read_audio(path: Path) -> Tuple[np.ndarray, int]:
    import soundfile as sf
    try:
        x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "a.wav"
            for cmd in (["sox", str(path), "-r", "16000", "-c", "1", str(wav)],
                        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-ar", "16000", "-ac", "1", str(wav)]):
                try:
                    subprocess.run(cmd, check=True, capture_output=True)
                    x, sr = sf.read(str(wav), dtype="float32", always_2d=False)
                    break
                except Exception:
                    continue
            else:
                raise RuntimeError(f"cannot decode {path} (soundfile, sox, ffmpeg failed; install sph2pipe?)")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


_WAVLM: Dict[Tuple[str, str], Any] = {}


def wavlm_embed(seg: np.ndarray, sr: int, cfg: dict) -> np.ndarray:
    """Mean over frames of the mean of transformer layers cfg['layers'] (one utterance, no padding)."""
    import torch
    key = (cfg["model"], cfg["device"])
    if key not in _WAVLM:
        from transformers import AutoFeatureExtractor, WavLMModel
        fe = AutoFeatureExtractor.from_pretrained(cfg["model"])
        model = WavLMModel.from_pretrained(cfg["model"]).to(cfg["device"]).eval()
        if cfg["device"].startswith("cuda"):
            model = model.half()
        _WAVLM[key] = (bool(getattr(fe, "do_normalize", False)), model)
    do_norm, model = _WAVLM[key]
    if sr != 16000:  # both corpora are 16 kHz; linear resampling as a fallback
        n = int(round(len(seg) * 16000 / sr))
        seg = np.interp(np.linspace(0, len(seg) - 1, n), np.arange(len(seg)), seg).astype(np.float32)
    max_len = int(cfg["max_sec"] * 16000)
    if len(seg) > max_len:  # keep the END of long utterances (final intonation), still causal
        seg = seg[-max_len:]
    if do_norm:
        seg = (seg - seg.mean()) / np.sqrt(seg.var() + 1e-7)
    dtype = next(model.parameters()).dtype
    with torch.no_grad():
        x = torch.from_numpy(seg.astype(np.float32)).to(cfg["device"], dtype=dtype)[None]
        hs = model(input_values=x, output_hidden_states=True).hidden_states
        lo, hi = cfg["layers"]
        h = torch.stack([hs[i] for i in range(lo, hi + 1)]).mean(0)[0]   # [T, H]
        return h.mean(0).float().cpu().numpy()


def process_meeting(job) -> Tuple[str, str, int, int]:
    (meeting, utts, files, cache, min_free_gb, delete_downloaded, delete_all, min_dur, wcfg) = job
    import opensmile
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)
    names = list(smile.feature_names)
    feats = np.full((len(utts), len(names)), np.nan, np.float32)
    wfeats = None
    downloaded, errors = [], []
    by_file: Dict[Path, List[int]] = defaultdict(list)
    for k, u in enumerate(utts):
        if u["file"] is not None:
            by_file[Path(u["file"])].append(k)
    for path, ks in by_file.items():
        url = files[str(path)]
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
            x, sr = read_audio(path)
        except Exception as exc:
            errors.append(str(exc))
            continue
        for k in ks:
            s, e = utts[k]["start"], utts[k]["end"]
            a, b = max(0, int(s * sr)), min(len(x), int(e * sr))
            if b <= a:
                continue
            seg = x[a:b]
            if len(seg) < int(min_dur * sr):  # pad short segments with silence (no future audio)
                seg = np.pad(seg, (0, int(min_dur * sr) - len(seg)))
            try:
                feats[k] = smile.process_signal(seg, sr).values[0]
            except Exception:
                pass
            if wcfg is not None:
                wseg = seg if len(seg) >= int(0.25 * sr) else np.pad(seg, (0, int(0.25 * sr) - len(seg)))
                try:
                    v = wavlm_embed(wseg, sr, wcfg)
                    if wfeats is None:
                        wfeats = np.full((len(utts), len(v)), np.nan, np.float32)
                    wfeats[k] = v
                except Exception as exc:
                    if len(errors) < 5:
                        errors.append(f"wavlm: {type(exc).__name__}: {exc}"[:200])
        del x
    for path in (set(downloaded) | (set(by_file) if delete_all else set())) if (delete_downloaded or delete_all) else ():
        try:
            path.unlink()
        except OSError:
            pass
    extra = {}
    if wcfg is not None:
        extra["W"] = (wfeats if wfeats is not None else np.full((len(utts), 1), np.nan, np.float32)).astype(np.float16)
        extra["wavlm_model"] = np.asarray(f"{wcfg['model']}|layers {wcfg['layers'][0]}-{wcfg['layers'][1]}")
    np.savez_compressed(cache / f"{meeting}.npz", ids=np.asarray([u["id"] for u in utts]), X=feats,
                        names=np.asarray(names), errors=np.asarray(errors), **extra)
    return meeting, "; ".join(errors[:3]), int(np.isfinite(feats[:, 0]).sum()), len(utts)


# =============================================================================
# Main
# =============================================================================

def causal_speaker_norm(df: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    """z-score of each key feature against the same speaker's EARLIER utterances in the meeting."""
    out = pd.DataFrame(index=df.index)
    df = df.sort_values(["meeting", "start"])
    for k in keys:
        grp = df.groupby(["meeting", "speaker"])[k]
        mean = grp.transform(lambda v: v.shift(1).expanding().mean())
        std = grp.transform(lambda v: v.shift(1).expanding().std())
        out.loc[df.index, f"{k}__spkz"] = ((df[k] - mean) / std.where(std > 1e-6)).clip(-5, 5)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["ami", "icsi"], required=True)
    ap.add_argument("--data-path", type=Path, required=True)
    ap.add_argument("--base-module", default=g.BASE_MODULE)
    ap.add_argument("--base-args", default="")
    ap.add_argument("--history-size", type=int, default=45)
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "./audio_data"),
                    help="Audio cache (same layout as download_headset_audio.py).")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-free-gb", type=float, default=8.0, help="Do not download when less is free.")
    ap.add_argument("--keep-audio", action="store_true", help="Keep files this run downloaded (default: delete).")
    ap.add_argument("--delete-all-audio", action="store_true",
                    help="Also delete headset files that were already on disk once a meeting is done.")
    ap.add_argument("--min-duration", type=float, default=0.1)
    ap.add_argument("--wavlm", action="store_true", help="Also extract WavLM utterance embeddings (GPU).")
    ap.add_argument("--wavlm-model", default="microsoft/wavlm-base-plus")
    ap.add_argument("--wavlm-layers", default="4-8", help="Transformer layers averaged (hidden_states indices).")
    ap.add_argument("--wavlm-devices", default="cuda:0", help="Comma list, assigned round-robin to meetings.")
    ap.add_argument("--wavlm-max-sec", type=float, default=15.0, help="Longer utterances: last N seconds.")
    ap.add_argument("--meetings", nargs="*", default=None, help="Only these meetings (smoke test).")
    ap.add_argument("--no-progress", action="store_true")
    ap.add_argument("--cache-name", default=None,
                    help="Per-meeting cache folder under <data-root>/prosody_cache (default: --dataset). Use a new "
                         "name whenever the utterance times differ from the gold corpus (e.g. VAD boundaries).")
    args = ap.parse_args()

    root = Path(args.data_root)
    cache = root / "prosody_cache" / (args.cache_name or args.dataset)
    cache.mkdir(parents=True, exist_ok=True)
    splits, _labels, ns = g.load_examples(args.data_path, args.history_size, args.no_progress, shlex.split(args.base_args))

    spk_map = ami_map(ns, root) if args.dataset == "ami" else icsi_map(ns, root)
    # raw record times, used when an Example carries no (valid) start/end
    try:
        import experiment_timing_agent as ta
        raw = ta.raw_streams(ns) or {}
    except Exception:
        raw = {}
    by_meeting: Dict[str, List[dict]] = defaultdict(list)
    unmapped = Counter()
    for rows in splits.values():
        for e in rows:
            s, t = att.times_of(e)
            if s is None or t is None or t <= s:
                st = raw.get(e.meeting_id)
                i = st.pos.get(e.record_id) if st is not None else None
                if i is not None:
                    s, t = st.start[i], st.end[i]
            spk = att.speaker_of(e)
            loc = spk_map.get((e.meeting_id, spk))
            if loc is None and args.dataset == "ami":
                loc = ami_fallback(e.meeting_id, spk, root)
            if loc is None:
                unmapped[e.meeting_id] += 1
            by_meeting[e.meeting_id].append({"id": e.unique_id, "speaker": spk, "start": s, "end": t,
                                             "file": str(loc[0]) if loc else None, "url": loc[1] if loc else None})
    if args.meetings:
        by_meeting = {m: v for m, v in by_meeting.items() if m in set(args.meetings)}
    n_unmapped = sum(unmapped.values())
    print(f"{args.dataset}: {len(by_meeting)} meetings, {sum(map(len, by_meeting.values()))} utterances; "
          f"{n_unmapped} without a headset mapping" + (f" (e.g. {unmapped.most_common(3)})" if n_unmapped else ""))

    def done(m: str) -> bool:
        f = cache / f"{m}.npz"
        if not f.exists():
            return False
        if not args.wavlm:
            return True
        with np.load(f, allow_pickle=False) as z:
            return "W" in z.files and z["W"].shape[1] > 1   # eGeMAPS-only caches are redone with WavLM

    todo = [m for m in sorted(by_meeting) if not done(m)]
    print(f"{len(by_meeting) - len(todo)} meetings cached, {len(todo)} to process "
          f"(free under {root}: {shutil.disk_usage(root).free / 1e9:.0f} GB)")
    devices = [d for d in args.wavlm_devices.split(",") if d] if args.wavlm else []
    lo, hi = (int(x) for x in args.wavlm_layers.split("-"))
    jobs = []
    for jn, m in enumerate(todo):
        wcfg = ({"model": args.wavlm_model, "device": devices[jn % len(devices)], "layers": (lo, hi),
                 "max_sec": args.wavlm_max_sec} if args.wavlm else None)
        utts = [u for u in by_meeting[m] if u["start"] is not None and u["end"] is not None]
        files = {u["file"]: u["url"] for u in utts if u["file"]}
        jobs.append((m, utts, files, cache, args.min_free_gb, not args.keep_audio, args.delete_all_audio,
                     args.min_duration, wcfg))
    report = []
    import multiprocessing as mp
    ctx = mp.get_context("spawn") if args.wavlm else None   # CUDA needs spawned workers
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = [ex.submit(process_meeting, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            m, err, ok, n = f.result()
            report.append({"meeting": m, "utterances": n, "with_features": ok, "errors": err})
            print(f"[{i}/{len(jobs)}] {m}: {ok}/{n} utterances" + (f"  ({err})" if err else ""), flush=True)

    # merge
    ids, Xs, Ws, names = [], [], [], None
    meta = {u["id"]: (m, u["speaker"], u["start"]) for m, us in by_meeting.items() for u in us}
    for m in sorted(by_meeting):
        f = cache / f"{m}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=False)
        ids += [str(x) for x in z["ids"]]
        Xs.append(z["X"])
        Ws.append(z["W"].astype(np.float32) if "W" in z.files else None)
        names = [str(x) for x in z["names"]]
    if not Xs:
        raise SystemExit("No meeting features were produced.")
    X = np.vstack(Xs).astype(np.float64)
    df = pd.DataFrame(X, columns=names)
    df["meeting"] = [meta[u][0] for u in ids]
    df["speaker"] = [meta[u][1] for u in ids]
    df["start"] = [meta[u][2] for u in ids]
    keys = [k for k in NORM_KEYS if k in names]
    z = causal_speaker_norm(df, keys)
    X_all = np.hstack([X, z.loc[df.index].values])
    all_names = names + list(z.columns)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if args.wavlm:
        dim = max((w.shape[1] for w in Ws if w is not None), default=1)
        W = np.vstack([w if (w is not None and w.shape[1] == dim) else np.full((len(x), dim), np.nan, np.float32)
                       for w, x in zip(Ws, Xs)])
        extra = {"W": W.astype(np.float16)}
        print(f"WavLM: {dim}-dim embeddings for {float(np.isfinite(W[:, 0]).mean()):.1%} of utterances")
    np.savez_compressed(args.out, ids=np.asarray(ids), X=X_all.astype(np.float32), names=np.asarray(all_names), **extra)
    cov = float(np.isfinite(X[:, 0]).mean())
    pd.DataFrame(report).to_csv(args.out.with_suffix(".report.csv"), index=False)
    print(f"Saved {args.out}: {len(ids)} utterances x {len(all_names)} features; {cov:.1%} with audio features")


if __name__ == "__main__":
    main()
