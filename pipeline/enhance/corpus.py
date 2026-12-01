"""Korpus- und Medien-Helfer.

Layout pro Session::

    data/sessions/<session_id>/
        raw.mkv          Rohaufnahme (Video + Audio, ungeschnitten)
        meta.json        Metadaten der Aufnahme
        audio16k.wav     aus raw.mkv extrahiert (16 kHz mono)
        utt/0001.mp4     geschnittene Utterance (25 fps, volle Bildgroesse)
        utt/0001.wav     dieselbe Utterance als 16 kHz mono
        manifest.jsonl   eine Zeile pro Utterance

Zusaetzlich sammelt ``data/corpus.jsonl`` alle Utterances ueber alle Sessions.
Das Mund-Cropping passiert NICHT hier, sondern im VSR-Loader des Repos
(MediaPipe/RetinaFace), damit Training und Inferenz identisch vorverarbeiten.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("AVSR_DATA", REPO_ROOT / "data"))


@dataclass
class Session:
    """Pfade einer Aufnahme-Session."""

    session_id: str

    @property
    def root(self) -> Path:
        return DATA_ROOT / "sessions" / self.session_id

    @property
    def raw(self) -> Path:
        return self.root / "raw.mkv"

    @property
    def meta(self) -> Path:
        return self.root / "meta.json"

    @property
    def wav(self) -> Path:
        return self.root / "audio16k.wav"

    @property
    def utt_dir(self) -> Path:
        return self.root / "utt"

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.jsonl"

    def utt_video(self, idx: int) -> Path:
        return self.utt_dir / f"{idx:04d}.mp4"

    def utt_audio(self, idx: int) -> Path:
        return self.utt_dir / f"{idx:04d}.wav"

    def ensure_dirs(self) -> "Session":
        self.utt_dir.mkdir(parents=True, exist_ok=True)
        return self


# --------------------------------------------------------------------------- #
# JSONL
# --------------------------------------------------------------------------- #

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_meta(session: Session) -> dict:
    if not session.meta.exists():
        return {}
    with open(session.meta, encoding="utf8") as fh:
        return json.load(fh)


def write_meta(session: Session, meta: dict) -> None:
    session.root.mkdir(parents=True, exist_ok=True)
    with open(session.meta, "w", encoding="utf8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- #
# ffmpeg
# --------------------------------------------------------------------------- #

def run(cmd: list[str], quiet: bool = True) -> subprocess.CompletedProcess:
    """Fuehrt ein Kommando aus und wirft bei Fehler mit Kontext."""
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Kommando fehlgeschlagen ({res.returncode}): {' '.join(cmd)}\n{res.stderr[-2000:]}"
        )
    if not quiet and res.stderr:
        print(res.stderr[-1000:])
    return res


def extract_audio16k(src: Path, dst: Path) -> Path:
    """16 kHz mono PCM aus einer beliebigen A/V-Datei ziehen."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(src),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(dst),
    ])
    return dst


def cut_clip(src: Path, start: float, end: float, dst_mp4: Path, dst_wav: Path, fps: int = 25) -> tuple[Path, Path]:
    """Schneidet [start, end) aus der Rohaufnahme.

    Video wird auf ``fps`` normiert (LRS3-Training lief mit 25 fps), Audio auf
    16 kHz mono. Beide Ausgaben starten bei 0, damit sie synchron bleiben.
    """
    dur = max(0.04, end - start)
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
        "-vf", f"fps={fps}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "16000", "-ac", "1",
        str(dst_mp4),
    ])
    run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(dst_wav),
    ])
    return dst_mp4, dst_wav


def probe_duration(src: Path) -> float:
    """Dauer in Sekunden via ffprobe."""
    res = run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(src),
    ])
    try:
        return float(res.stdout.strip())
    except ValueError:
        return 0.0
