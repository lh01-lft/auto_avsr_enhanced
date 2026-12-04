"""Trainingskorpus aus den eigenen ASR-Segmenten bauen.

Anders als ``multivsr_build`` werden die Clipgrenzen nicht aus fremden
Zeitstempeln übernommen, sondern aus der Transkription **derselben Tonspur**
(``enhance.asr_segments``). Damit kann der Text nicht am falschen Bild kleben --
der Fehler, der das Modell vorher zu einem Sprachstatistik-Generator machte.

    python -m enhance.build_from_asr --asr data/asr --videos /pfad --out data/cstm_asr
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from . import multivsr_build as mb

REPO_ROOT = Path(__file__).resolve().parents[2]
FPS = 25.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asr", type=Path, default=REPO_ROOT / "data/asr")
    ap.add_argument("--videos", type=Path, default=Path("/home/lo/tmp/multivsr-raw"))
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data/cstm_asr")
    ap.add_argument("--labels", type=Path, default=REPO_ROOT / "data/labels/asr.csv")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 3))
    ap.add_argument("--min-dur", type=float, default=0.8)
    ap.add_argument("--max-dur", type=float, default=12.0)
    args = ap.parse_args()

    jobs: list[tuple] = []
    counter = 0
    for seg_file in sorted(args.asr.glob("*.jsonl")):
        video = seg_file.stem
        src = next((p for p in args.videos.glob(f"{video}.*")
                    if p.suffix.lower() in (".mkv", ".mp4", ".webm")), None)
        if src is None:
            print(f"  {video}: Quelldatei fehlt, übersprungen")
            continue
        for line in seg_file.read_text(encoding="utf8").splitlines():
            seg = json.loads(line)
            dur = float(seg["end"]) - float(seg["start"])
            if not (args.min_dur <= dur <= args.max_dur):
                continue
            if len(seg["text"].split()) < 2:
                continue
            counter += 1
            name = f"{video}_{counter:06d}"
            jobs.append((str(src), name, float(seg["start"]), dur, seg["text"], str(args.out)))

    if not jobs:
        print("Keine Segmente gefunden", file=__import__("sys").stderr)
        return 2
    print(f"{len(jobs)} Segmente aus {len(list(args.asr.glob('*.jsonl')))} Videos, {args.workers} Prozesse")

    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=mb._worker_init, initargs=(True,)) as pool:
        for i, res in enumerate(pool.map(mb._process_clip, jobs, chunksize=4), start=1):
            results.append(res)
            if i % 200 == 0 or i == len(jobs):
                ok = sum(1 for r in results if r["status"] == "ok")
                print(f"  {i}/{len(jobs)}  ok={ok}  ({i/max(time.time()-t0,1e-6):.1f} Clips/s)", flush=True)

    ok = [r for r in results if r["status"] == "ok"]
    stats: dict[str, int] = {}
    for r in results:
        stats[r["status"]] = stats.get(r["status"], 0) + 1

    args.labels.parent.mkdir(parents=True, exist_ok=True)
    with open(args.labels, "w", encoding="utf8", newline="") as fh:
        for r in ok:
            fh.write(f"cstm, cstm_video_seg24s/{r['name']}.mp4, {r['frames']}, {r['token_ids']}\n")

    summary = {
        "segments": len(results),
        "clips_ok": len(ok),
        "hours_ok": round(sum(r["frames"] for r in ok) / FPS / 3600, 2),
        "status": stats,
        "labels": str(args.labels),
    }
    (args.out.parent / "build_asr_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
