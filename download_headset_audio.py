#!/usr/bin/env python3
"""Download individual-headset (IHM) audio for the AMI and ICSI meetings used in the study.

Layout (DATA_ROOT defaults to "./audio_data"; the space is intentional):
  <DATA_ROOT>/AMI/<meeting>/audio/<meeting>.Headset-<k>.wav       k = 0..4 (absent ones skipped)
  <DATA_ROOT>/ICSI/<meeting>/chan<c>.sph                          c = 0-9,A,B (absent ones skipped)
  <DATA_ROOT>/ICSI/ICSI_original_transcripts/...                  speaker -> headset channel map (MRT)
  <DATA_ROOT>/audio_manifest.csv                                  one row per file: status, bytes, path

Sources (University of Edinburgh mirror, the same URLs the lhotse AMI/ICSI recipes use):
  AMI  : http://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/<m>/audio/<m>.Headset-<k>.wav
  ICSI : http://groups.inf.ed.ac.uk/ami/ICSIsignals/SPH/<m>/chan<c>.sph
  MRT  : http://groups.inf.ed.ac.uk/ami/ICSICorpusAnnotations/ICSI_original_transcripts.zip
The meeting lists are taken from the study's own data folders (only meetings we use are fetched).
Resumable: finished files are skipped, partial downloads go to *.part and are restarted.
AMI and ICSI are distributed under their own licences (AMI: CC BY 4.0; check ICSI terms before use).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "http://groups.inf.ed.ac.uk/ami"
ICSI_CHANNELS = list("0123456789AB")


def meetings_from_folder(folder: Path) -> list:
    ids = set()
    for f in sorted(folder.glob("*.json")):
        try:
            obj = json.load(open(f, encoding="utf-8"))
        except Exception:
            ids.add(f.stem)
            continue
        recs = obj if isinstance(obj, list) else next((v for v in obj.values() if isinstance(v, list)), []) \
            if isinstance(obj, dict) else []
        found = {str(r.get("meeting_id")) for r in recs[:50] if isinstance(r, dict) and r.get("meeting_id")}
        ids |= found or {f.stem}
    return sorted(ids)


def fetch(url: str, dest: Path, retries: int, timeout: int) -> tuple:
    if dest.exists() and dest.stat().st_size > 0:
        return "exists", dest.stat().st_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r, open(part, "wb") as out:
                shutil.copyfileobj(r, out, length=1 << 20)
            part.rename(dest)
            return "ok", dest.stat().st_size
        except urllib.error.HTTPError as e:
            if part.exists():
                part.unlink()
            if e.code == 404:
                return "absent", 0  # channel / headset does not exist for this meeting
            err = f"http {e.code}"
        except Exception as e:  # network hiccup: retry
            if part.exists():
                part.unlink()
            err = f"{type(e).__name__}: {e}"
        time.sleep(min(60, 5 * attempt))
    return f"failed ({err})", 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "./audio_data"))
    p.add_argument("--ami-json", default="data/meetings_all", help="AMI study data (meeting list).")
    p.add_argument("--icsi-json", default="data/meetings_ICSI", help="MRDA/ICSI study data (meeting list).")
    p.add_argument("--datasets", nargs="+", default=["ami", "icsi"], choices=["ami", "icsi"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--retries", type=int, default=4)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--dry-run", action="store_true", help="List what would be downloaded, fetch nothing.")
    args = p.parse_args()

    root = Path(args.data_root)
    jobs = []
    if "ami" in args.datasets:
        ami = meetings_from_folder(Path(args.ami_json))
        print(f"AMI: {len(ami)} meetings from {args.ami_json}")
        for m in ami:
            for k in range(5):
                jobs.append(("AMI", m, f"Headset-{k}",
                             f"{BASE}/AMICorpusMirror/amicorpus/{m}/audio/{m}.Headset-{k}.wav",
                             root / "AMI" / m / "audio" / f"{m}.Headset-{k}.wav"))
    if "icsi" in args.datasets:
        icsi = meetings_from_folder(Path(args.icsi_json))
        print(f"ICSI: {len(icsi)} meetings from {args.icsi_json}")
        for m in icsi:
            for c in ICSI_CHANNELS:
                jobs.append(("ICSI", m, f"chan{c}", f"{BASE}/ICSIsignals/SPH/{m}/chan{c}.sph",
                             root / "ICSI" / m / f"chan{c}.sph"))
        jobs.append(("ICSI", "_annotations", "mrt", f"{BASE}/ICSICorpusAnnotations/ICSI_original_transcripts.zip",
                     root / "ICSI" / "ICSI_original_transcripts.zip"))
    if args.dry_run:
        for j in jobs[:10]:
            print("  ", j[3], "->", j[4])
        print(f"... {len(jobs)} candidate files (absent headsets/channels are skipped at download time)")
        return

    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free / 1e9
    print(f"Free space under {root}: {free:.0f} GB (expect roughly 30 GB AMI + 50-60 GB ICSI)")
    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch, url, dest, args.retries, args.timeout): (ds, m, ch, url, dest)
                for ds, m, ch, url, dest in jobs}
        for fut in as_completed(futs):
            ds, m, ch, url, dest = futs[fut]
            status, size = fut.result()
            rows.append({"dataset": ds, "meeting": m, "channel": ch, "status": status, "bytes": size,
                         "path": str(dest), "url": url})
            done += 1
            if status not in ("absent",) and (done % 25 == 0 or status.startswith("failed")):
                print(f"[{done}/{len(jobs)}] {ds} {m} {ch}: {status} ({size / 1e6:.0f} MB)", flush=True)

    mrt = root / "ICSI" / "ICSI_original_transcripts.zip"
    if mrt.exists():
        with zipfile.ZipFile(mrt) as z:
            z.extractall(root / "ICSI" / "ICSI_original_transcripts")

    rows.sort(key=lambda r: (r["dataset"], r["meeting"], r["channel"]))
    with open(root / "audio_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for ds in ("AMI", "ICSI"):
        sub = [r for r in rows if r["dataset"] == ds and r["meeting"] != "_annotations"]
        if not sub:
            continue
        got = [r for r in sub if r["status"] in ("ok", "exists")]
        failed = [r for r in sub if r["status"].startswith("failed")]
        meet_with = {r["meeting"] for r in got}
        meet_all = {r["meeting"] for r in sub}
        print(f"{ds}: {len(got)} headset files ({sum(r['bytes'] for r in got) / 1e9:.1f} GB) for "
              f"{len(meet_with)}/{len(meet_all)} meetings; {len(failed)} failed"
              + (f"; meetings without audio: {sorted(meet_all - meet_with)[:10]}" if meet_all - meet_with else ""))
    print(f"Manifest: {root / 'audio_manifest.csv'}  (rerun the same command to retry failed files)")
    sys.exit(1 if any(r["status"].startswith("failed") for r in rows) else 0)


if __name__ == "__main__":
    main()
