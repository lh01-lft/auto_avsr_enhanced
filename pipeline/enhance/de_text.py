"""Deutscher Text-Transform (Gegenstueck zu ``datamodule.transforms.TextTransform``).

Das Repo hardcodet englische SPM-Pfade. Fuer Deutsch brauchen wir dieselbe
Logik mit deutschem Vokabular -- inklusive der Normalisierung, mit der das
Vokabular trainiert wurde. Ohne sie wuerde z. B. der Satzpunkt als ``<unk>``
enden und das Modell lernt Muell.
"""

from __future__ import annotations

import re
from pathlib import Path

import sentencepiece
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SP_MODEL_PATH = REPO_ROOT / "spm/unigram_de/de_unigram4000.model"
DICT_PATH = REPO_ROOT / "spm/unigram_de/de_unigram4000_units.txt"

_KEEP = re.compile(r"[^a-zäöüß0-9' \-]")
_SPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Kleinschreibung, Sonderzeichen weg -- identisch zu ``de_vocab.normalize``."""
    text = text.strip().lower()
    text = _KEEP.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


class TextTransformDe:
    """Mapping zwischen deutscher Schreibweise und Token-IDs."""

    def __init__(self, sp_model_path: Path = SP_MODEL_PATH, dict_path: Path = DICT_PATH):
        if not Path(sp_model_path).exists():
            raise FileNotFoundError(
                f"{sp_model_path} fehlt -- erst 'python -m enhance.de_vocab' laufen lassen"
            )
        self.spm = sentencepiece.SentencePieceProcessor(model_file=str(sp_model_path))
        units = open(dict_path, encoding="utf8").read().splitlines()
        self.hashmap = {unit.split()[0]: unit.split()[-1] for unit in units}
        # 0 ist CTC-Blank, danach die Units in Dateireihenfolge, zuletzt <eos>
        self.token_list = ["<blank>"] + list(self.hashmap.keys()) + ["<eos>"]
        self.ignore_id = -1

    def tokenize(self, text: str) -> torch.Tensor:
        pieces = self.spm.EncodeAsPieces(normalize_text(text))
        ids = [self.hashmap.get(piece, self.hashmap["<unk>"]) for piece in pieces]
        return torch.tensor(list(map(int, ids)))

    def post_process(self, token_ids: torch.Tensor | list[int]) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        text = "".join(self.token_list[i] for i in token_ids if 0 <= i < len(self.token_list))
        return text.replace("\u2581", " ").replace("<eos>", "").strip()

    @property
    def vocab_size(self) -> int:
        return len(self.token_list)
