"""Deutsches Trainings-/Validierungs-Set fuer das VSR-Modell.

Liest die Label-Liste, die ``enhance.multivsr_build`` schreibt::

    cstm, cstm_video_seg24s/<name>.mp4, <frames>, <id id id ...>

Die Token-IDs stehen mit Leerzeichen getrennt (eindeutig), anders als im
Original-Repo, das sie ohne Trenner aneinanderhaengt.
"""

from __future__ import annotations

import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from datamodule.transforms import VideoTransform

from .video import read_video_rgb


class GermanVSRDataset(Dataset):
    def __init__(
        self,
        labels: str | Path,
        root: str | Path,
        subset: str = "train",
        max_frames: int = 1600,
        min_frames_per_token: int = 2,
        max_frames_per_clip: int = 300,
    ) -> None:
        self.root = Path(root)
        self.transform = VideoTransform(subset)
        self.items: list[tuple[Path, list[int]]] = []
        with open(labels, encoding="utf8") as fh:
            for line in fh:
                parts = [p.strip() for p in line.strip().split(",")]
                if len(parts) < 4 or not parts[1]:
                    continue
                rel = parts[1]
                ids = [int(t) for t in parts[3].split()] if parts[3] else []
                if not ids:
                    continue
                frames = int(float(parts[2]))
                # Ausreisser nach oben kosten unverhaeltnismaessig VRAM
                if frames > max_frames_per_clip:
                    continue
                # Zu viele Tokens fuer zu wenige Frames macht CTC unloesbar und
                # die Loss explodiert (espnet bestraft das mit 1e10).
                if frames < len(ids) * min_frames_per_token:
                    continue
                self.items.append((self.root / rel, ids))
        if not self.items:
            raise RuntimeError(f"keine nutzbaren Zeilen in {labels}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        path, ids = self.items[idx]
        frames = read_video_rgb(path)  # (T, 96, 96, 3)
        video = torch.from_numpy(frames).permute(0, 3, 1, 2)  # (T, C, H, W)
        video = self.transform(video)  # -> (T, 1, 88, 88)
        return {"input": video, "target": torch.tensor(ids, dtype=torch.long)}


def collate(batch: list[dict], pad_val: float = 0.0) -> dict:
    """Inputs auf maximale Framezahl padden, Targets mit -1 (ignore_id)."""
    lengths = torch.tensor([len(item["input"]) for item in batch], dtype=torch.long)
    max_len = int(lengths.max())
    sample_shape = batch[0]["input"].shape[1:]
    inputs = batch[0]["input"].new_zeros((len(batch), max_len, *sample_shape))
    for i, item in enumerate(batch):
        inputs[i, : len(item["input"])] = item["input"]

    tgt_lens = [len(item["target"]) for item in batch]
    max_tgt = max(tgt_lens)
    targets = torch.full((len(batch), max_tgt), -1, dtype=torch.long)
    for i, item in enumerate(batch):
        targets[i, : len(item["target"])] = item["target"]

    return {"inputs": inputs, "input_lengths": lengths, "targets": targets}


def batch_by_frames(
    dataset: GermanVSRDataset,
    lengths: list[int],
    max_frames: int,
    shuffle: bool = True,
) -> list[list[int]]:
    """Batches so buendeln, dass die Framezahl pro Batch begrenzt bleibt."""
    order = list(range(len(dataset)))
    if shuffle:
        random.shuffle(order)
    order.sort(key=lambda i: lengths[i])
    batches: list[list[int]] = []
    current: list[int] = []
    current_max = 0
    for idx in order:
        n = lengths[idx]
        new_max = max(current_max, n)
        if current and new_max * (len(current) + 1) > max_frames:
            batches.append(current)
            current = []
            current_max = 0
        current.append(idx)
        current_max = max(current_max, n)
    if current:
        batches.append(current)
    if shuffle:
        random.shuffle(batches)
    return batches


def scan_lengths(labels: str | Path) -> list[int]:
    """Framezahlen aus der Label-Liste (Spalte 3)."""
    out: list[int] = []
    with open(labels, encoding="utf8") as fh:
        for line in fh:
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) >= 4 and parts[3]:
                out.append(int(float(parts[2])))
    return out
