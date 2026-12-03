"""Wortabdeckung der Prompt-Liste messen.

Die Frage "welche Woerter muss das Tool zuerst koennen" beantwortet sich aus
der Frequenz: die Top 100 deutschen Woerter machen ~53 % aller gesprochenen
Tokens aus, die Top 300 ~68 %. Dieses Werkzeug prueft, wie gut eine
Prompt-Liste diese Ranges abdeckt.

    python -m enhance.word_coverage prompts.txt --freq freq_de.txt --top 300
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

TOKEN = re.compile(r"[A-Za-zÄÖÜäöüß']+")
STOP_FILLER = set()


def load_frequency(path: Path) -> list[tuple[str, int]]:
    """Frequenzliste im Format 'wort anzahl' je Zeile, absteigend sortiert."""
    out: list[tuple[str, int]] = []
    with open(path, encoding="utf8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    out.append((parts[0].lower(), int(parts[1])))
                except ValueError:
                    continue
    return out


def tokens_of(text: str) -> list[str]:
    return [t.lower() for t in TOKEN.findall(text)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prompts", type=Path)
    ap.add_argument("--freq", type=Path, required=True, help="Frequenzliste (de_50k.txt)")
    ap.add_argument("--top", type=int, default=300, help="Range, gegen den geprueft wird")
    args = ap.parse_args(argv)

    freq = load_frequency(args.freq)
    total = sum(c for _, c in freq)
    rank = {w: i + 1 for i, (w, _) in enumerate(freq)}

    text = args.prompts.read_text(encoding="utf8")
    toks = tokens_of(text)
    if not toks:
        print("Keine Woerter in der Prompt-Datei", file=sys.stderr)
        return 2

    uniq = set(toks)
    top = freq[: args.top]
    top_words = {w for w, _ in top}

    in_top = uniq & top_words
    coverage = sum(c for w, c in top if w in uniq) / total * 100
    top_token_share = sum(c for _, c in top) / total * 100

    print(f"Prompts: {len(toks)} Tokens, {len(uniq)} verschiedene Woerter")
    print(f"Top {args.top} Ranges deckt {top_token_share:.1f} % aller Sprache ab")
    print(f"Davon in den Prompts enthalten: {len(in_top)} von {args.top} ({len(in_top) / args.top * 100:.1f} %)")
    print(f"Token-Abdeckung der Prompts (Anteil am Gesamtkorpus): {coverage:.1f} %")

    missing = [(w, c) for w, c in top if w not in uniq]
    print(f"\nFehlende Top-Woerter: {len(missing)}")
    print("  " + " ".join(w for w, _ in missing[:60]))

    # Woerter ausserhalb der Range (spezifisch, aber selten)
    rare = [w for w in uniq if rank.get(w, 10**9) > args.top]
    print(f"\nSeltene Woerter in den Prompts (Rang > {args.top}): {len(rare)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
