"""MultiVSR-Metadaten + YouTube-Videos -> fertiges Trainings-Set fuer Deutsch.

Das Repo erwartet pro Aeusserung ein Video mit zugeschnittenem Mund und eine
Textdatei, plus eine Label-Liste::

    cstm, cstm_video_seg24s/<name>.mp4, <frames>, <token_ids>

Dieses Skript schneidet die Clips aus den heruntergeladenen Videos, laesst
MediaPipe das Gesicht finden, schneidet den Mund auf 96x96 und schreibt das
Label mit den IDs des deutschen SPM. Clips ohne erkanntes Gesicht werden
verworfen und gezaehlt.

    python -m enhance.multivsr_build --csv multivsr_de.csv --videos /pfad --out data/cstm
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "preparation"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

FPS = 25  # MultiVSR gibt Laengen in Frames bei 25 fps an


def _worker_init(use_german: bool) -> None:
    """MediaPipe + Text-Transform pro Prozess einmal aufbauen."""
    global _LOADER, _TEXT, _WRITE
    from preparation.data.data_module import AVSRDataLoader
    from enhance.de_text import TextTransformDe
    from enhance.video import read_video_rgb_range, write_video_rgb

    _LOADER = AVSRDataLoader(modality="video", detector="mediapipe", convert_gray=False)
    _TEXT = TextTransformDe()
    _WRITE = (read_video_rgb_range, write_video_rgb)
    _ = use_german


def _process_clip(job: tuple[str, str, float, float, str, str]) -> dict:
    """Ein Clip: schneiden, Mund finden, croppen, speichern, Label bauen."""
    video_path, name, start, duration, text, out_dir = job
    read_video_rgb_range, write_video_rgb = _WRITE
    out_video = Path(out_dir) / "cstm_video_seg24s" / f"{name}.mp4"
    out_text = Path(out_dir) / "cstm_text_seg24s" / f"{name}.txt"
    try:
        frames = read_video_rgb_range(video_path, start, duration, fps=FPS)
        if len(frames) < 8:
            return {"name": name, "status": "zu_kurz", "frames": len(frames)}
        landmarks = _LOADER.landmarks_detector(frames)
        if all(l is None for l in landmarks):
            return {"name": name, "status": "kein_gesicht", "frames": len(frames)}
        cropped = _LOADER.video_process(frames, landmarks)
        if cropped is None or len(cropped) < 8:
            return {"name": name, "status": "crop_fehler", "frames": len(frames)}
        write_video_rgb(out_video, cropped, fps=FPS)
        ids = _TEXT.tokenize(text).tolist()
        if not ids:
            return {"name": name, "status": "leerer_text", "frames": len(cropped)}
        out_text.parent.mkdir(parents=True, exist_ok=True)
        out_text.write_text(text, encoding="utf8")
        return {
            "name": name,
            "status": "ok",
            "frames": len(cropped),
            "tokens": len(ids),
            "token_ids": " ".join(str(i) for i in ids),
            "text": text,
        }
    except Exception as exc:  # noqa: BLE001 - ein kaputter Clip soll den Lauf nicht stoppen
        return {"name": name, "status": f"fehler:{type(exc).__name__}", "frames": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, required=True, help="gefilterte MultiVSR-Zeilen (lang=de)")
    ap.add_argument("--videos", type=Path, required=True, help="Verzeichnis mit heruntergeladenen Videos")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data/cstm")
    ap.add_argument("--labels", type=Path, default=REPO_ROOT / "data/labels/train.csv")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 3))
    ap.add_argument("--limit-clips", type=int, default=0, help="0 = alle")
    ap.add_argument("--min-words", type=int, default=2)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv, encoding="utf8")))
    by_video: dict[str, list[dict]] = defaultdict(list)
    for i, row in enumerate(rows):
        row["_idx"] = i
        by_video[row["file_path"].split("/")[0]].append(row)

    jobs: list[tuple] = []
    for video, clips in by_video.items():
        path = args.videos / f"{video}.mp4"
        if not path.exists():
            # yt-dlp kann auch mkv/webm liefern
            for alt in (".mkv", ".webm"):
                if (args.videos / f"{video}{alt}").exists():
                    path = args.videos / f"{video}{alt}"
                    break
            else:
                continue
        for clip in clips:
            text = clip["transcript"].strip()
            if len(text.split()) < args.min_words:
                continue
            # BEIDE Spalten sind in Frames bei 25 fps -- nicht Sekunden.
            # (Ein 28-min-Video haette sonst Zeitmarken bis 314 min.)
            start = float(clip["start"]) / FPS
            dur = int(clip["length"]) / FPS
            # file_path ist nur ein grobes Segment (viele Saetze darin) --
            # als Dateiname wuerden sich die Clips gegenseitig ueberschreiben.
            clip_idx = int(clip.get("_idx", 0))
            name = f"{video}_{clip_idx:06d}"
            jobs.append((str(path), name, start, dur, text, str(args.out)))
            if args.limit_clips and len(jobs) >= args.limit_clips:
                break
        if args.limit_clips and len(jobs) >= args.limit_clips:
            break

    if not jobs:
        print("Keine passenden Videos im Verzeichnis gefunden.", file=sys.stderr)
        return 2
    print(f"{len(jobs)} Clips aus {len(by_video)} Videos, {args.workers} Prozesse")

    t0 = time.time()
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init, initargs=(True,)) as pool:
        for i, res in enumerate(pool.map(_process_clip, jobs, chunksize=4), start=1):
            results.append(res)
            if i % 50 == 0 or i == len(jobs):
                ok = sum(1 for r in results if r["status"] == "ok")
                rate = i / max(time.time() - t0, 1e-6)
                print(f"  {i}/{len(jobs)}  ok={ok}  ({rate:.1f} Clips/s)")

    ok = [r for r in results if r["status"] == "ok"]
    stats: dict[str, int] = defaultdict(int)
    for r in results:
        stats[r["status"]] += 1

    args.labels.parent.mkdir(parents=True, exist_ok=True)
    with open(args.labels, "w", encoding="utf8", newline="") as fh:
        for r in ok:
            fh.write(f"cstm, cstm_video_seg24s/{r['name']}.mp4, {r['frames']}, {r['token_ids']}\n")

    summary = {
        "clips_total": len(results),
        "clips_ok": len(ok),
        "frames_ok": sum(r["frames"] for r in ok),
        "hours_ok": round(sum(r["frames"] for r in ok) / FPS / 3600, 2),
        "status": dict(stats),
        "labels": str(args.labels),
    }
    (args.out.parent / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
