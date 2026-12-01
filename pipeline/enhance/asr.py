"""Ground-Truth-Transkription mit faster-whisper (DE/EN).

Die ASR liefert zwei Dinge:
1. den Referenztext pro Utterance (das "Label" fuer spaeteres Training),
2. die Segmentgrenzen, an denen wir die Rohaufnahme schneiden.

Mit ``vad_filter=True`` nutzt faster-whisper intern Silero-VAD, wir brauchen
also keinen separaten VAD-Schritt.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Word:
    text: str
    start: float
    end: float
    prob: float


@dataclass
class Segment:
    start: float
    end: float
    text: str
    avg_logprob: float
    no_speech_prob: float
    words: list[Word] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


class Transcriber:
    """Duenne Huelle um faster_whisper.WhisperModel."""

    def __init__(
        self,
        model_size: str = "large-v3",
        device: str = "auto",
        compute_type: str = "auto",
        download_root: str | None = None,
    ) -> None:
        from faster_whisper import WhisperModel

        self.model_size = model_size
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            download_root=download_root,
        )

    def transcribe(
        self,
        audio_path: str,
        language: str = "de",
        beam_size: int = 5,
        vad_filter: bool = True,
        vad_min_silence_ms: int = 300,
        condition_on_previous_text: bool = False,
    ) -> tuple[list[Segment], dict]:
        segments, info = self.model.transcribe(
            audio_path,
            language=language,
            beam_size=beam_size,
            vad_filter=vad_filter,
            vad_parameters={"min_silence_duration_ms": vad_min_silence_ms},
            word_timestamps=True,
            condition_on_previous_text=condition_on_previous_text,
        )
        out: list[Segment] = []
        for seg in segments:
            words = [
                Word(text=w.word, start=w.start, end=w.end, prob=float(w.probability or 0.0))
                for w in (seg.words or [])
            ]
            out.append(
                Segment(
                    start=float(seg.start),
                    end=float(seg.end),
                    text=(seg.text or "").strip(),
                    avg_logprob=float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                    no_speech_prob=float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
                    words=words,
                )
            )
        meta = {
            "language": getattr(info, "language", language),
            "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
            "duration": float(getattr(info, "duration", 0.0) or 0.0),
            "model_size": self.model_size,
        }
        return out, meta


def split_long_segment(seg: Segment, max_duration: float) -> list[Segment]:
    """Zerlegt zu lange Segmente an Wortgrenzen.

    Lip-Reading-Modelle arbeiten auf kurzen Fenstern; Segmente ueber ~10 s
    driften in der Qualitaet und passen nicht in ein Trainingsfenster.
    """
    if seg.duration <= max_duration or len(seg.words) < 2:
        return [seg]

    n_chunks = int(seg.duration // max_duration) + 1
    target = seg.duration / n_chunks
    chunks: list[list[Word]] = [[] for _ in range(n_chunks)]

    for w in seg.words:
        idx = min(int((w.start - seg.start) // target), n_chunks - 1)
        chunks[idx].append(w)

    out: list[Segment] = []
    for words in chunks:
        if not words:
            continue
        out.append(
            Segment(
                start=words[0].start,
                end=words[-1].end,
                text=" ".join(w.text.strip() for w in words).strip(),
                avg_logprob=seg.avg_logprob,
                no_speech_prob=seg.no_speech_prob,
                words=words,
            )
        )
    return out


def split_segments(segments: list[Segment], max_duration: float, min_duration: float = 0.4) -> list[Segment]:
    """Splittet lange Segmente und verwirft zu kurze Reste."""
    out: list[Segment] = []
    for seg in segments:
        out.extend(split_long_segment(seg, max_duration))
    return [s for s in out if s.duration >= min_duration and s.text.strip()]
