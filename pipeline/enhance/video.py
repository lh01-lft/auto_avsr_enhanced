"""Videoframes ohne torchvision/PyAV lesen.

``torchvision.io.read_video`` reicht den Parameter ``metadata_errors`` an PyAV
weiter, den PyAV 16+ nicht mehr kennt -- je nach Versionslage bricht das Lesen
also ab. ffmpeg kann dasselbe ohnehin schneller und ohne Versionsabhaengigkeit:
Frames als RGB24 von der Pipe, Breite/Hoehe aus ffprobe.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


def probe_video(path: str | Path) -> tuple[int, int, float]:
    """(Breite, Hoehe, fps) eines Videostroms."""
    out = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    width, height = int(out[0]), int(out[1])
    num, _, den = out[2].partition("/")
    fps = float(num) / float(den or 1)
    return width, height, fps


def read_video_rgb(path: str | Path, max_frames: int | None = None) -> np.ndarray:
    """Frames als uint8-Array in Form (T, H, W, 3), RGB -- wie torchvision."""
    width, height, _fps = probe_video(path)
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    if max_frames:
        cmd[-1:-1] = ["-frames:v", str(max_frames)]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frame_bytes = width * height * 3
    if frame_bytes == 0:
        raise RuntimeError(f"ungueltige Videogeometrie fuer {path}")
    n = len(raw) // frame_bytes
    if n == 0:
        raise RuntimeError(f"keine Frames gelesen aus {path}")
    return np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, height, width, 3)
