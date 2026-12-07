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


def read_video_rgb_range(
    path: str | Path, start: float = 0.0, duration: float | None = None,
    fps: float | None = None,
) -> np.ndarray:
    """Frames ab ``start`` (Sekunden), optional ``duration`` lang.

    Sucht vor dem Input (schnell) und schneidet danach exakt, damit die
    Bildanzahl zur Tonspur passt.
    """
    width, height, _fps = probe_video(path)
    cmd = ["ffmpeg", "-v", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    if fps:
        # Quellvideos haben 24/25/30/50 fps; das Modell wurde auf 25 fps
        # trainiert. Ohne Umsampling laufen Mundbewegungen zu schnell oder
        # zu langsam und die Features passen nicht mehr.
        cmd += ["-vf", f"fps={fps:g}"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frame_bytes = width * height * 3
    n = len(raw) // frame_bytes
    if n == 0:
        return np.zeros((0, height, width, 3), dtype=np.uint8)
    return np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, height, width, 3)


def write_video_rgb(path: str | Path, frames: np.ndarray, fps: int = 25) -> Path:
    """Frames (T, H, W, 3) als H.264-Video schreiben -- ohne torchvision/PyAV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if frames.size == 0:
        raise RuntimeError(f"keine Frames zum Schreiben fuer {path}")
    height, width = frames.shape[1:3]
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        str(path),
    ]
    proc = subprocess.run(cmd, input=frames.astype(np.uint8).tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg-Schreibfehler: {proc.stderr[-500:]!r}")
    return path
