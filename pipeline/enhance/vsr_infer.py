"""VSR-Inferenz: Audio aus, nur Mundbild -> Text.

Nutzt die Bausteine des Repos (``E2E``-Conformer, ``VideoTransform``,
Beam-Search-Decoder) damit Vorverarbeitung und Modell exakt dem Training
entsprechen. Der Mund wird per MediaPipe/RetinaFace aus dem Clip geschnitten --
derselbe Pfad wie bei der Datensatz-Preparation.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "preparation"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402
from datamodule.transforms import TextTransform, VideoTransform  # noqa: E402
from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E  # noqa: E402
from lightning import get_beam_search_decoder  # noqa: E402
from preparation.data.data_module import AVSRDataLoader

from .video import read_video_rgb
from .progress import Progress
from .preview import save_preview, mouth_roi


class _FFmpegVideoLoader(AVSRDataLoader):
    """AVSRDataLoader mit ffmpeg-Frameloader statt torchvision/PyAV."""

    def load_video(self, data_filename):  # noqa: D102 - Signatur des Repos
        return read_video_rgb(data_filename)  # noqa: E402


@dataclass
class VSRResult:
    text: str
    token_ids: list[int]
    frames: int
    seconds: float


class VSRInfer:
    def __init__(
        self,
        ckpt_path: str | Path,
        detector: str = "mediapipe",
        device: str | None = None,
        convert_gray: bool = False,
        progress: Progress | None = None,
        preview_dir: str | Path | None = None,
    ) -> None:
        # "auto" heisst: GPU wenn vorhanden, sonst CPU
        wanted = device or "auto"
        if wanted == "auto":
            wanted = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(wanted)
        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]

        # Vokabular am Checkpoint erkennen: 5049 = englisch (LRS3-SPM),
        # 4002 = unser deutsches SPM. So funktioniert derselbe Code fuer beide.
        odim = int(state["decoder.output_layer.weight"].shape[0])
        if odim == 5049:
            self.text_transform = TextTransform()
        else:
            from .de_text import TextTransformDe

            self.text_transform = TextTransformDe()
            if self.text_transform.vocab_size != odim:
                raise ValueError(
                    f"Checkpoint hat {odim} Klassen, deutsches Vokabular "
                    f"{self.text_transform.vocab_size} -- passt nicht"
                )
        self.token_list = self.text_transform.token_list

        self.model = E2E(len(self.token_list), "video", ctc_weight=0.1)
        self.model.load_state_dict(state)
        self.model.eval().to(self.device)

        self.beam_search = get_beam_search_decoder(self.model, self.token_list)
        self.video_transform = VideoTransform("test")
        self.loader = _FFmpegVideoLoader(
            modality="video",
            detector=detector,
            convert_gray=convert_gray,
            gpu_type="cuda" if self.device.type == "cuda" else "cpu",
        )
        self.ckpt_path = str(ckpt_path)
        self.detector = detector
        self.progress = progress
        self.preview_dir = Path(preview_dir) if preview_dir else None

    def decode(self, video_path: str | Path, utt_id: str = "", ref: str = "", asr: str = "") -> VSRResult:
        t0 = time.time()
        # Schritte einzeln, damit Originalbild und Landmarks fuer die Vorschau
        # verfuegbar bleiben (load_data wuerde nur den Crop zurueckgeben).
        raw = self.loader.load_video(str(video_path))
        landmarks = self.loader.landmarks_detector(raw)
        cropped = self.loader.video_process(raw, landmarks)
        if cropped is None:
            raise TypeError("video_process lieferte None")
        frames = torch.as_tensor(cropped)
        # Repo-Layout: (T, H, W, C) -> (T, C, H, W), wie in datamodule/av_dataset.py
        if frames.dim() == 4:
            frames = frames.permute(0, 3, 1, 2)
        x = self.video_transform(frames)
        with torch.inference_mode():
            x = x.to(self.device)
            feat = self.model.frontend(x.unsqueeze(0))
            feat = self.model.proj_encoder(feat)
            enc, _ = self.model.encoder(feat, None)
            nbest = self.beam_search(enc.squeeze(0))
            best = [h.asdict() for h in nbest[:1]][0]
            token_ids = [int(t) for t in best["yseq"][1:]]
            ids = torch.tensor(token_ids)
            text = self.text_transform.post_process(ids).replace("<eos>", "").strip()
        if self.preview_dir is not None and landmarks is not None:
            mid = len(raw) // 2
            mid_lm = landmarks[mid] if landmarks[mid] is not None else next(
                (l for l in landmarks if l is not None), None)
            if mid_lm is not None:
                try:
                    path = save_preview(
                        raw[mid], mid_lm, cropped, self.preview_dir / f"{utt_id or 'utt'}.jpg",
                        ref=ref, hyp=text, asr=asr,
                    )
                    if self.progress:
                        x0, y0, w, h = mouth_roi(mid_lm)
                        self.progress.emit("mouth", utt_id=utt_id, bbox=[x0, y0, w, h],
                                           preview=str(path), text=text)
                except Exception as exc:  # noqa: BLE001 - Vorschau darf nie das Ergebnis kippen
                    if self.progress:
                        self.progress.emit("warn", utt_id=utt_id, message=str(exc))

        return VSRResult(
            text=text,
            token_ids=token_ids,
            frames=int(x.shape[0]),
            seconds=round(time.time() - t0, 3),
        )

    def info(self) -> dict:
        return {
            "checkpoint": self.ckpt_path,
            "detector": self.detector,
            "device": str(self.device),
            "vocab_size": len(self.token_list),
        }
