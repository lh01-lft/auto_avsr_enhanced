"""Konsistenzpruefung: SPM-Units <-> Checkpoint-Vokabular.

Die Dateien ``spm/unigram/unigram5000.model`` und ``..._units.txt`` sind die
Original-Assets aus ``mpc001/auto_avsr`` (MD5 siehe INSTRUCTION.md). Sie
DUERFEN nicht aus dem .model neu erzeugt werden: die Units-Datei stammt aus dem
Multi-Dataset-Training und enthaelt 5047 Eintraege, das .model hat 5000 Pieces.

Fuer die released Modelle gilt immer: ``len(token_list) == odim`` des
Checkpoints, mit ``token_list = ["<blank>"] + units + ["<eos>"]``.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

EXPECTED_UNITS_MD5 = "e652da86609085b8f77e5cffcd1943bd"
EXPECTED_MODEL_MD5 = "f2f6e8407b86538cf0c635a534eda799"


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def check(units: Path, model: Path, ckpt: Path | None = None) -> bool:
    ok = True
    for path, expected, label in (
        (units, EXPECTED_UNITS_MD5, "units"),
        (model, EXPECTED_MODEL_MD5, "spm model"),
    ):
        if not path.exists():
            print(f"FEHLT: {path}")
            ok = False
            continue
        got = md5(path)
        match = "OK" if got == expected else "ABWEICHUNG"
        print(f"{label:10s} {path.name:28s} md5={got} {match}")
        if got != expected:
            print(f"           erwartet: {expected}")
            ok = False

    if units.exists():
        n_units = len([ln for ln in units.read_text(encoding="utf8").splitlines() if ln.strip()])
        token_len = n_units + 2  # <blank> und <eos>
        print(f"units-Zeilen: {n_units} -> token_list_len {token_len}")
        if ckpt is not None and ckpt.exists():
            import torch

            state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
            odim = int(state["decoder.output_layer.weight"].shape[0])
            match = "OK" if odim == token_len else "MISMATCH"
            print(f"checkpoint odim: {odim} -> {match}")
            ok = ok and odim == token_len
    return ok


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--units", type=Path, default=repo / "spm/unigram/unigram5000_units.txt")
    ap.add_argument("--spm", type=Path, default=repo / "spm/unigram/unigram5000.model")
    ap.add_argument("--ckpt", type=Path, default=None)
    args = ap.parse_args()
    raise SystemExit(0 if check(args.units, args.spm, args.ckpt) else 1)


if __name__ == "__main__":
    main()
