"""Kommandozeile der Enhance-Pipeline.

    python -m enhance ingest --session 2026-12-01_de_01 --lang de
    python -m enhance vsr    --session 2026-12-01_de_01 --ckpt models/vsr_trlrs3vox2_base.pth
    python -m enhance score  --session 2026-12-01_de_01
    python -m enhance all    --session 2026-12-01_de_01 --lang de --ckpt ...

Aufruf immer aus dem Verzeichnis ``pipeline/`` (oder mit ``PYTHONPATH=pipeline``),
damit ``enhance`` importierbar ist.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import corpus, score
from .corpus import Session


def _load_manifest(session: Session) -> list[dict]:
    return corpus.read_jsonl(session.manifest)


def _save_manifest(session: Session, rows: list[dict]) -> None:
    corpus.write_jsonl(session.manifest, rows)


def _segments_from_markers(session: Session, markers: list[dict]) -> list[dict]:
    """Satzgrenzen aus den N-Markern der Aufnahme-App.

    Die App schreibt beim Druck auf N eine Marke mit der Zeitmarke und dem
    gerade gesprochenen Prompt-Text. Damit ist der Referenztext exakt bekannt
    -- besser als jede ASR-Schaetzung.
    """
    segs: list[dict] = []
    prev = 0.0
    for m in markers:
        t = float(m.get("t", 0.0))
        if t - prev < 0.2:  # Doppeldruck ignorieren
            prev = max(prev, t)
            continue
        segs.append(
            {
                "start": prev,
                "end": t,
                "text": str(m.get("prompt_text", "")).strip(),
                "prompt_index": m.get("prompt_index"),
            }
        )
        prev = t
    return segs


def cmd_ingest(args: argparse.Namespace) -> int:
    session = Session(args.session).ensure_dirs()
    if not session.raw.exists():
        print(f"FEHLER: {session.raw} fehlt (erst capture.sh oder liprec laufen lassen)", file=sys.stderr)
        return 2

    print(f"[1/3] Audio extrahieren -> {session.wav.name}")
    corpus.extract_audio16k(session.raw, session.wav)

    from .asr import Transcriber, split_segments
    from .progress import Progress

    progress = Progress(args.progress)
    progress.emit("start", session=session.session_id, steps=["clips", "asr", "vsr"])

    transcriber = Transcriber(model_size=args.model, device=args.device, compute_type=args.compute_type)

    markers_file = session.root / "markers.jsonl"
    markers = corpus.read_jsonl(markers_file)
    rows: list[dict] = []

    if markers:
        # Weg A: mitgeschnittene Satzmarker -> Prompt ist die Referenz
        segs = _segments_from_markers(session, markers)
        print(f"[2/3] {len(segs)} Satzmarker gefunden – ASR laeuft pro Clip zur Kontrolle ...")
        print("[3/3] Clips schneiden ...")
        for idx, seg in enumerate(segs, start=1):
            vid = session.utt_video(idx)
            wav = session.utt_audio(idx)
            dur = max(0.04, seg["end"] - seg["start"])
            if dur < args.min_utt:
                continue
            corpus.cut_clip(session.raw, seg["start"], seg["end"], vid, wav, fps=args.fps)
            progress.emit("step", step="clips", i=idx, n=len(segs), utt_id=f"{session.session_id}_{idx:04d}")
            asr_text, asr_conf = "", 0.0
            try:
                asr_segs, _info = transcriber.transcribe(str(wav), language=args.lang)
                asr_text = " ".join(s.text for s in asr_segs).strip()
                asr_conf = min((s.avg_logprob for s in asr_segs), default=0.0)
                progress.emit("step", step="asr", i=idx, n=len(segs),
                              utt_id=f"{session.session_id}_{idx:04d}", text=asr_text)
            except Exception as exc:  # noqa: BLE001
                print(f"      ASR-Warnung fuer {vid.name}: {exc}")
            rows.append(
                {
                    "utt_id": f"{session.session_id}_{idx:04d}",
                    "session": session.session_id,
                    "idx": idx,
                    "start": round(seg["start"], 3),
                    "end": round(seg["end"], 3),
                    "duration": round(dur, 3),
                    "lang": args.lang,
                    "ref": seg["text"],
                    "ref_source": "prompt",
                    "prompt_index": seg.get("prompt_index"),
                    "asr": asr_text,
                    "asr_avg_logprob": round(asr_conf, 4),
                    "n_words": len(seg["text"].split()),
                    "video": str(vid.relative_to(corpus.REPO_ROOT)),
                    "audio": str(wav.relative_to(corpus.REPO_ROOT)),
                    "split": args.split,
                }
            )
    else:
        # Weg B: keine Marker -> ASR-Segmente sind die Grenzen (Frei-Sprechen)
        print(f"[2/3] Transkribieren (Whisper {args.model}, {args.lang}) ...")
        segments, info = transcriber.transcribe(session.wav, language=args.lang)
        segments = split_segments(segments, max_duration=args.max_utt, min_duration=args.min_utt)
        print(f"      {len(segments)} Utterances, Spracherkennung: {info['language']} ({info['language_probability']:.2f})")
        print("[3/3] Clips schneiden ...")
        for idx, seg in enumerate(segments, start=1):
            vid = session.utt_video(idx)
            wav = session.utt_audio(idx)
            corpus.cut_clip(session.raw, seg.start, seg.end, vid, wav, fps=args.fps)
            rows.append(
                {
                    "utt_id": f"{session.session_id}_{idx:04d}",
                    "session": session.session_id,
                    "idx": idx,
                    "start": round(seg.start, 3),
                    "end": round(seg.end, 3),
                    "duration": round(seg.duration, 3),
                    "lang": args.lang,
                    "ref": seg.text,
                    "ref_source": "asr",
                    "asr": seg.text,
                    "asr_avg_logprob": round(seg.avg_logprob, 4),
                    "asr_no_speech": round(seg.no_speech_prob, 4),
                    "n_words": len(seg.text.split()),
                    "video": str(vid.relative_to(corpus.REPO_ROOT)),
                    "audio": str(wav.relative_to(corpus.REPO_ROOT)),
                    "split": args.split,
                }
            )

    meta = corpus.read_meta(session)
    meta.update(
        {
            "asr_model": args.model,
            "lang": args.lang,
            "n_utts": len(rows),
            "ref_source": "prompt" if markers else "asr",
            "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
    )
    corpus.write_meta(session, meta)
    _save_manifest(session, rows)
    corpus.append_jsonl(corpus.DATA_ROOT / "corpus.jsonl", rows)
    progress.emit("ingest_done", n=len(rows), manifest=str(session.manifest))
    progress.close()
    print(f"OK: {len(rows)} Utterances in {session.manifest}")
    return 0


def cmd_vsr(args: argparse.Namespace) -> int:
    rows = _load_manifest(Session(args.session))
    if not rows:
        print("FEHLER: kein Manifest -- erst 'ingest' laufen lassen", file=sys.stderr)
        return 2
    if args.limit:
        rows = rows[: args.limit]

    from .vsr_infer import VSRInfer
    from .progress import Progress

    progress = Progress(args.progress)
    progress.emit("start", session=args.session, steps=["mouth", "vsr"])

    print(f"Modell laden: {args.ckpt}")
    engine = VSRInfer(args.ckpt, detector=args.detector, device=args.device,
                      progress=progress, preview_dir=args.preview_dir)
    print("  " + json.dumps(engine.info(), ensure_ascii=False))

    t0 = time.time()
    for i, row in enumerate(rows, start=1):
        video = Path(corpus.REPO_ROOT) / row["video"]
        try:
            res = engine.decode(video, utt_id=row.get("utt_id", ""), ref=row.get("ref", ""),
                                asr=row.get("asr", ""))
            row.update({"hyp": res.text, "vsr_frames": res.frames, "vsr_seconds": res.seconds})
            progress.emit("utterance", i=i, n=len(rows), utt_id=row.get("utt_id"),
                          ref=row.get("ref", ""), asr=row.get("asr", ""), hyp=res.text,
                          seconds=res.seconds)
        except Exception as exc:  # noqa: BLE001 - eine kaputte Utterance soll den Lauf nicht killen
            row.update({"hyp": "", "vsr_error": f"{type(exc).__name__}: {exc}"})
        print(f"  [{i}/{len(rows)}] {row['utt_id']}  {res.seconds if 'res' in dir() else 0:.2f}s  {row.get('hyp', '')[:60]!r}")

    _save_manifest(Session(args.session), rows)
    progress.emit("vsr_done", n=len(rows))
    progress.close()
    print(f"OK: VSR fuer {len(rows)} Utterances in {time.time() - t0:.1f}s")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    session = Session(args.session)
    rows = _load_manifest(session)
    if not rows:
        print("FEHLER: kein Manifest", file=sys.stderr)
        return 2

    for row in rows:
        row.update(score.score_pair(row.get("ref", ""), row.get("hyp", "")))

    _save_manifest(session, rows)
    agg = score.aggregate(rows)

    lines = [
        f"# VSR-Report `{session.session_id}`",
        "",
        f"- Utterances: **{agg['n_utts']}**",
        f"- Referenzwoerter: **{agg['ref_words']}**",
        f"- **Korpus-WER: {agg['wer'] * 100:.1f} %**" if agg["wer"] is not None else "- Korpus-WER: n/a",
        f"- CER (Mittel): {agg['cer'] * 100:.1f} %" if agg["cer"] is not None else "",
        f"- perfekt erkannt: {agg['perfect_ratio'] * 100:.0f} %",
        "",
        "| Utterance | Dauer | WER | Referenz (ASR) | Hypothese (VSR) |",
        "|---|---|---|---|---|",
    ]
    for row in sorted(rows, key=lambda r: (r.get("wer") or 0), reverse=True)[: args.top]:
        wer = "n/a" if row.get("wer") is None else f"{row['wer'] * 100:.0f}%"
        ref = (row.get("ref") or "").replace("|", "/")[:90]
        hyp = (row.get("hyp") or "").replace("|", "/")[:90]
        lines.append(f"| {row['utt_id']} | {row['duration']:.1f}s | {wer} | {ref} | {hyp} |")

    report = session.root / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf8")

    from .progress import Progress
    with Progress(args.progress, append=True) as prog:
        prog.emit("done", wer=agg.get("wer"), n_utts=agg.get("n_utts"), report=str(report))
    print("\n".join(lines[:8]))
    print(f"\nReport: {report}")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    rc = cmd_ingest(args)
    if rc:
        return rc
    rc = cmd_vsr(args)
    if rc:
        return rc
    return cmd_score(args)


def cmd_check_vocab(args: argparse.Namespace) -> int:
    from .verify_vocab import check

    repo = corpus.REPO_ROOT
    ok = check(
        args.units or repo / "spm/unigram/unigram5000_units.txt",
        args.spm or repo / "spm/unigram/unigram5000.model",
        args.ckpt or (repo / "models/vsr_trlrs3vox2_base.pth"),
    )
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="enhance", description="Aufnahme -> ASR -> VSR -> Scoring")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--session", required=True, help="Session-ID (Verzeichnis unter data/sessions)")
        p.add_argument("--limit", type=int, default=0, help="nur die ersten N Utterances (0 = alle)")
        p.add_argument("--device", default="auto", help="auto|cuda|cpu (Weiterleitung an Whisper/VSR)")
        p.add_argument("--progress", default=None, help="JSONL-Datei mit Fortschrittsereignissen fuer die App")
        p.add_argument("--preview-dir", default=None, help="Verzeichnis fuer Vorschaubilder pro Aeusserung")

    p_ing = sub.add_parser("ingest", help="Audio extrahieren, transkribieren, Clips schneiden")
    add_common(p_ing)
    p_ing.add_argument("--lang", default="de", choices=["de", "en"])
    p_ing.add_argument("--model", default="large-v3")
    p_ing.add_argument("--compute-type", default="auto")
    p_ing.add_argument("--max-utt", type=float, default=8.0, help="max. Utterance-Dauer in s")
    p_ing.add_argument("--min-utt", type=float, default=0.4)
    p_ing.add_argument("--fps", type=int, default=25)
    p_ing.add_argument("--split", default="train", choices=["train", "val", "test"])
    p_ing.set_defaults(func=cmd_ingest)

    p_vsr = sub.add_parser("vsr", help="VSR-Inferenz auf den Clips")
    add_common(p_vsr)
    p_vsr.add_argument("--ckpt", default="models/vsr_trlrs3vox2_base.pth")
    p_vsr.add_argument("--detector", default="mediapipe", choices=["mediapipe", "retinaface"])
    p_vsr.set_defaults(func=cmd_vsr)

    p_score = sub.add_parser("score", help="WER/CER berechnen und Report schreiben")
    add_common(p_score)
    p_score.add_argument("--top", type=int, default=15)
    p_score.set_defaults(func=cmd_score)

    p_all = sub.add_parser("all", help="ingest + vsr + score")
    add_common(p_all)
    p_all.add_argument("--lang", default="de", choices=["de", "en"])
    p_all.add_argument("--model", default="large-v3")
    p_all.add_argument("--compute-type", default="auto")
    p_all.add_argument("--max-utt", type=float, default=8.0)
    p_all.add_argument("--min-utt", type=float, default=0.4)
    p_all.add_argument("--fps", type=int, default=25)
    p_all.add_argument("--split", default="train", choices=["train", "val", "test"])
    p_all.add_argument("--ckpt", default="models/vsr_trlrs3vox2_base.pth")
    p_all.add_argument("--detector", default="mediapipe", choices=["mediapipe", "retinaface"])
    p_all.add_argument("--top", type=int, default=15)
    p_all.set_defaults(func=cmd_all)

    p_vocab = sub.add_parser("check-vocab", help="SPM-Units gegen Checkpoint-Vokabular pruefen")
    p_vocab.add_argument("--units", type=Path, default=None)
    p_vocab.add_argument("--spm", type=Path, default=None)
    p_vocab.add_argument("--ckpt", type=Path, default=None)
    p_vocab.set_defaults(func=cmd_check_vocab)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
