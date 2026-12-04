"""Eigene Zeitsegmente aus dem Video-Ton erzeugen (statt fremder Zeitstempel).

Der Anlass: Die MultiVSR-Zeitstempel sind segmentrelativ und passen nicht zu
unseren Downloads -- das Modell sah Bilder von einer Stelle und Text von einer
anderen und konnte nur die Sprachverteilung lernen.

Dieser Schritt transkribiert die Quellvideos selbst (faster-whisper large-v3)
und schneidet daraus Segmente mit **garantiert passenden** Zeiten. Das ist
genau der Weg, den das Originalprojekt "Auto-AVSR" beschreibt: automatische
Labels aus der Tonspur.

    python -m enhance.asr_segments --videos /pfad/zu/videos --out data/asr
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from .asr import _load_audio_16k, split_long_segment

REPO_ROOT = Path(__file__).resolve().parents[2]


def transcribe_video(transcriber, path: Path, language: str, max_seg: float) -> list[dict]:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
        wav = Path(fh.name)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vn",
             "-ac", "1", "-ar", "16000", str(wav)],
            check=True,
        )
        segments, info = transcriber.transcribe(str(wav), language=language)
    finally:
        wav.unlink(missing_ok=True)

    out: list[dict] = []
    for seg in segments:
        for piece in split_long_segment(seg, max_seg):
            text = piece.text.strip()
            if len(text.split()) < 2 or piece.duration < 0.5:
                continue
            out.append({
                "start": round(piece.start, 3),
                "end": round(piece.end, 3),
                "text": text,
                "logprob": round(piece.avg_logprob, 3),
            })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--videos", type=Path, default=Path("/home/lo/tmp/multivsr-raw"))
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data/asr")
    ap.add_argument("--lang", default="de")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="int8_float16",
                    help="int8_float16 spart Speicher gegenueber float16")
    ap.add_argument("--max-seg", type=float, default=12.0)
    args = ap.parse_args()

    from .asr import Transcriber

    args.out.mkdir(parents=True, exist_ok=True)
    transcriber = Transcriber(model_size=args.model, device=args.device,
                              compute_type=args.compute_type)

    videos = sorted(p for p in args.videos.iterdir()
                    if p.suffix.lower() in (".mkv", ".mp4", ".webm"))
    total_min = 0.0
    for i, path in enumerate(videos, 1):
        target = args.out / f"{path.stem.split('.')[0]}.jsonl"
        if target.exists() and target.stat().st_size > 0:
            print(f"[{i}/{len(videos)}] {path.name}: vorhanden, übersprungen")
            continue
        segs = transcribe_video(transcriber, path, args.lang, args.max_seg)
        with open(target, "w", encoding="utf8") as fh:
            for seg in segs:
                fh.write(json.dumps(seg, ensure_ascii=False) + "\n")
        minutes = sum(s["end"] - s["start"] for s in segs) / 60
        total_min += minutes
        print(f"[{i}/{len(videos)}] {path.name}: {len(segs)} Segmente, {minutes:.1f} min Sprache", flush=True)

    print(f"\nfertig: {total_min/60:.2f} h Sprache in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
