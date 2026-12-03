"""Deutsches SentencePiece-Modell + Units-Datei im Format des Repos bauen.

Das Repo braucht zwei Dinge:

* ein SentencePiece-Modell, das Text in Teilstuecke zerlegt (``EncodeAsPieces``),
* eine ``*_units.txt``, die jedem Teilstueck eine **ID** gibt.

Wichtig: Die IDs stehen NICHT in der Reihenfolge des SentencePiece-Modells,
sondern alphabetisch -- genau so erzeugt es ``spm/train.sh`` (``sort | uniq``)
und so erwarten es die released Checkpoints. Der Decoder gibt IDs aus, die
gegen ``token_list`` (aus der Units-Datei) aufgeloest werden; das SPM liefert
nur die Segmentierung.

    python -m enhance.de_vocab --text de.txt --vocab-size 4000 --out spm/unigram_de/de_unigram4000
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import sentencepiece

KEEP = re.compile(r"[^a-zäöüß0-9' \-]")
SPACE = re.compile(r"\s+")
SPECIALS = {"<unk>", "<s>", "</s>"}


def normalize(line: str) -> str:
    """Kleinschreibung, Sonderzeichen raus, Whitespace glätten."""
    text = line.strip().lower()
    text = KEEP.sub(" ", text)
    return SPACE.sub(" ", text).strip()


def looks_like_speech(line: str) -> bool:
    """Grobe Filterung von Untertitel-Muell (Namen, Musiknoten, URLs)."""
    if len(line.split()) < 3:
        return False
    letters = sum(ch.isalpha() for ch in line)
    if letters / max(len(line), 1) < 0.6:
        return False
    if "http" in line or "www." in line or "@" in line:
        return False
    return True


def prepare_text(src: Path, dst: Path, limit: int | None = None) -> int:
    kept = 0
    with open(src, encoding="utf8", errors="ignore") as fin, open(dst, "w", encoding="utf8") as fout:
        for line in fin:
            if not looks_like_speech(line):
                continue
            clean = normalize(line)
            if len(clean.split()) < 3:
                continue
            fout.write(clean + "\n")
            kept += 1
            if limit and kept >= limit:
                break
    return kept


def train_spm(text: Path, prefix: Path, vocab_size: int, character_coverage: float = 1.0) -> Path:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    sentencepiece.SentencePieceTrainer.Train(
        input=str(text),
        model_prefix=str(prefix),
        vocab_size=vocab_size,
        model_type="unigram",
        character_coverage=character_coverage,
        bos_id=-1,
        eos_id=-1,
        unk_id=0,
        pad_id=-1,
        normalization_rule_name="identity",  # wir normalisieren selbst
        input_sentence_size=5_000_000,
        shuffle_input_sentence=True,
        num_threads=8,
    )
    return prefix.with_suffix(".model")


def write_units(model: Path, out: Path) -> int:
    """Units-Datei: '<unk> 1', dann alle Pieces alphabetisch ab ID 2."""
    spm = sentencepiece.SentencePieceProcessor(model_file=str(model))
    pieces = sorted(
        spm.id_to_piece(i) for i in range(spm.vocab_size()) if spm.id_to_piece(i) not in SPECIALS
    )
    lines = ["<unk> 1"]
    for offset, piece in enumerate(pieces, start=2):
        lines.append(f"{piece} {offset}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf8")
    return len(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--text", type=Path, nargs="+", required=True, help="Rohtext (ein Satz pro Zeile)")
    ap.add_argument("--vocab-size", type=int, default=4000)
    ap.add_argument("--out", type=Path, default=Path("spm/unigram_de/de_unigram4000"))
    ap.add_argument("--limit", type=int, default=2_000_000, help="max. Saetze aus dem Rohtext")
    ap.add_argument("--work", type=Path, default=Path("data/de_spm"))
    args = ap.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    combined = args.work / "clean.txt"
    total = 0
    with open(combined, "w", encoding="utf8") as fout:
        for src in args.text:
            tmp = args.work / (src.stem + ".clean")
            n = prepare_text(src, tmp, limit=args.limit - total)
            total += n
            with open(tmp, encoding="utf8") as fin:
                for line in fin:
                    fout.write(line)
            print(f"  {src.name}: {n} Saetze")
            if total >= args.limit:
                break
    print(f"Trainingssaetze gesamt: {total}")

    model = train_spm(combined, args.out, args.vocab_size)
    units = args.out.parent / (args.out.name + "_units.txt")
    n_units = write_units(model, units)
    print(f"SPM:   {model}")
    print(f"Units: {units} ({n_units} Eintraege) -> token_list_len {n_units + 2}")

    # Kurzer Selbsttest
    spm = sentencepiece.SentencePieceProcessor(model_file=str(model))
    sample = "der zug nach hamburg fährt heute leider zwanzig minuten später"
    pieces = spm.encode(sample, out_type=str)
    print(f"Test:  {len(sample.split())} Woerter -> {len(pieces)} Tokens "
          f"({len(sample) / max(len(pieces), 1):.2f} Zeichen/Token)")
    print("       " + " ".join(pieces))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
