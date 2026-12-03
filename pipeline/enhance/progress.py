"""Fortschritts-Events fuer die Aufnahme-App.

Die Verarbeitung laeuft in Python, die App ist in Rust. Statt Prozessausgaben
zu parsen, schreibt die Pipeline eine JSONL-Datei: eine Zeile pro Ereignis,
sofort geflusht. Die App liest sie im Sekundentakt und zeigt den Ablauf an.

Ereignistypen:
    {"event": "start",  "session": ..., "steps": [...]}
    {"event": "step",   "step": "clips"|"asr"|"mouth"|"vsr", "i": 3, "n": 128}
    {"event": "utterance", "utt_id": ..., "ref": ..., "asr": ..., "hyp": ...,
     "wer": ..., "preview": "/pfad/vorschau.jpg"}
    {"event": "done",   "report": ..., "wer": ...}
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class Progress:
    """Schreibt Ereignisse als JSONL; ohne Pfad passiert nichts."""

    def __init__(self, path: str | Path | None, append: bool = False) -> None:
        self.path = Path(path) if path else None
        self._fh = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Beim Score-Schritt an dieselbe Datei anhaengen statt sie zu leeren
            self._fh = open(self.path, "a" if append else "w", encoding="utf8")

    def emit(self, event: str, **fields: Any) -> None:
        if not self._fh:
            return
        record = {"event": event, "t": round(time.time(), 3), **fields}
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "Progress":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
