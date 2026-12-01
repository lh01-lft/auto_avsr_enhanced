"""Fehlermasse: WER/CER zwischen ASR-Referenz und VSR-Hypothese.

Der WER wird ueber den ganzen Korpus aus Summe der Editieroperationen geteilt
durch Summe der Referenzwoerter berechnet -- nicht als Mittel der Einzel-WER,
sonst verzerren kurze Utterances das Ergebnis.
"""

from __future__ import annotations

import re

import jiwer

_PUNCT = re.compile(r"[^\w\s']", flags=re.UNICODE)
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = (text or "").lower()
    text = _PUNCT.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def score_pair(ref: str, hyp: str) -> dict:
    ref_n, hyp_n = normalize(ref), normalize(hyp)
    if not ref_n:
        return {
            "wer": None, "cer": None, "subs": 0, "ins": 0, "dels": 0,
            "hits": 0, "ref_words": 0, "hyp_words": len(hyp_n.split()),
        }
    out = jiwer.process_words(ref_n, hyp_n)
    return {
        "wer": round(out.wer, 4),
        "cer": round(jiwer.cer(ref_n, hyp_n), 4),
        "subs": int(out.substitutions),
        "ins": int(out.insertions),
        "dels": int(out.deletions),
        "hits": int(out.hits),
        "ref_words": len(ref_n.split()),
        "hyp_words": len(hyp_n.split()),
    }


def aggregate(rows: list[dict]) -> dict:
    """Korpus-WER/CER aus den vorberechneten Einzelwerten."""
    total_ref = sum(r.get("ref_words") or 0 for r in rows)
    if total_ref == 0:
        return {"n_utts": len(rows), "ref_words": 0, "wer": None, "cer": None}
    edits = sum((r.get("subs") or 0) + (r.get("ins") or 0) + (r.get("dels") or 0) for r in rows)
    hyp_words = sum(r.get("hyp_words") or 0 for r in rows)
    wers = [r["wer"] for r in rows if r.get("wer") is not None]
    cers = [r["cer"] for r in rows if r.get("cer") is not None]
    return {
        "n_utts": len(rows),
        "ref_words": total_ref,
        "hyp_words": hyp_words,
        "edits": edits,
        "wer": round(edits / total_ref, 4),
        "cer": round(sum(cers) / len(cers), 4) if cers else None,
        "wer_macro": round(sum(wers) / len(wers), 4) if wers else None,
        "perfect_ratio": round(sum(1 for r in rows if r.get("wer") == 0.0) / max(len(rows), 1), 4),
    }
