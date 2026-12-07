"""Lokales Monitoring für Aufnahmen, Korpus und Remote-Training.

    python -m enhance.monitor --port 8765

Zwei Abteile:

* **Lokal** – unsere Sessions (Aufnahmen mit Mund-ROI, Transkripten, WER),
  der Trainingskorpus (nach Quellvideo gruppiert, filterbar), die Downloads
  (Quellvideos *mit* ihren extrahierten Clips) und der MultiVSR-Katalog.
* **Remote** – der Trainingsrechner: GPU-Auslastung, Temperatur, Leistung,
  Takt, Epochentabelle, Validierungsbeispiele und Log.

Minuten werden doppelt ausgewiesen: aus den Label-Dateien (Frames/25) und –
auf Knopfdruck – gemessen aus den Videodateien per ffprobe.
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_from_directory

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "data"
SESSIONS = DATA / "sessions"
THUMBS = DATA / "thumbs"
FPS = 25.0

app = Flask(__name__, static_folder=None)

# --- Remote-Trainingsrechner -------------------------------------------------
REMOTE_HOST = os.environ.get("AVSR_REMOTE_HOST", "root@172.29.20.124")
REMOTE_KEY = os.environ.get("AVSR_REMOTE_KEY", "/home/lo/.ssh/id_ed25519_pve")
REMOTE_REPO = os.environ.get("AVSR_REMOTE_REPO", "/root/auto_avsr_enhanced")
REMOTE_EXP = os.environ.get("AVSR_REMOTE_EXP", "exp/gpu_run1")
REMOTE_LOG = os.environ.get("AVSR_REMOTE_LOG", "/root/train_gpu1.log")
REMOTE_EPOCHS = int(os.environ.get("AVSR_REMOTE_EPOCHS", "30"))

_remote_cache: dict[str, tuple[float, str]] = {}

# --- Caches ------------------------------------------------------------------
_labels: list[list[str]] | None = None
_durations: dict[str, float] = {}
_durations_lock = threading.Lock()
_clip_texts: dict[str, str] = {}


def _ssh(command: str, timeout: float = 10.0) -> str:
    try:
        res = subprocess.run(
            ["ssh", "-i", REMOTE_KEY, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
             "-o", "StrictHostKeyChecking=accept-new", "-o", f"ConnectTimeout={int(timeout)}",
             REMOTE_HOST, command],
            capture_output=True, text=True, timeout=timeout + 5,
        )
        return res.stdout if res.returncode == 0 else f"__FEHLER__ {res.stderr.strip()[:300]}"
    except (subprocess.SubprocessError, OSError) as exc:
        return f"__FEHLER__ {type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------- #
# Helfer
# --------------------------------------------------------------------------- #

def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _rel(path: Path) -> str | None:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return None


def _label_rows() -> list[list[str]]:
    """Zeilen der Label-Liste: [dataset, relpfad, frames, ids]."""
    global _labels
    if _labels is None:
        path = DATA / "labels" / "all.csv"
        rows: list[list[str]] = []
        if path.exists():
            with open(path, encoding="utf8") as fh:
                for line in fh:
                    parts = [p.strip() for p in line.strip().split(",")]
                    if len(parts) >= 4 and parts[1]:
                        rows.append(parts)
        _labels = rows
    return _labels


def _clip_path(parts: list[str]) -> Path:
    return DATA / parts[0] / parts[1]


def _clip_text(parts: list[str]) -> str:
    key = Path(parts[1]).name
    if key in _clip_texts:
        return _clip_texts[key]
    path = DATA / parts[0] / parts[1].replace("cstm_video_seg24s", "cstm_text_seg24s").replace(".mp4", ".txt")
    try:
        text = path.read_text(encoding="utf8").strip()
    except OSError:
        text = ""
    _clip_texts[key] = text
    return text


def _video_of(clip_name: str) -> str:
    """Clipname ist <video>_<6-stellige Nummer>; Video-IDs dürfen _ enthalten."""
    stem = Path(clip_name).stem
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def _poster(src: Path, key: str, at: float = 0.0) -> str | None:
    """Standbild erzeugen (einmalig) und als /files-Pfad zurückgeben."""
    THUMBS.mkdir(parents=True, exist_ok=True)
    out = THUMBS / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', key)}.jpg"
    if not out.exists() or out.stat().st_size == 0:
        cmd = ["ffmpeg", "-y", "-v", "error"]
        if at > 0:
            cmd += ["-ss", f"{at:.2f}"]
        cmd += ["-i", str(src), "-frames:v", "1", "-vf", "scale=360:-2", "-q:v", "4", str(out)]
        try:
            subprocess.run(cmd, capture_output=True, timeout=25)
        except subprocess.SubprocessError:
            return None
    return _rel(out) if out.exists() and out.stat().st_size > 0 else None


def _probe_duration(path: Path) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
        return float(out)
    except (ValueError, subprocess.SubprocessError):
        return 0.0


def _duration(clip_name: str, clip_path: Path) -> float:
    """Echte Clipdauer, gecacht (ffprobe ist billig, aber 2282x nicht)."""
    if clip_name in _durations:
        return _durations[clip_name]
    value = _probe_duration(clip_path)
    with _durations_lock:
        _durations[clip_name] = value
    return value


def _load_duration_cache() -> None:
    path = DATA / "clip_durations.json"
    if path.exists():
        try:
            _durations.update({k: float(v) for k, v in json.loads(path.read_text()).items()})
        except (json.JSONDecodeError, ValueError):
            pass


# --------------------------------------------------------------------------- #
# Lokale Ansichten
# --------------------------------------------------------------------------- #

@app.get("/")
def index() -> Response:
    return Response(INDEX_HTML, mimetype="text/html")


@app.get("/api/sessions")
def api_sessions() -> Response:
    items = []
    if SESSIONS.exists():
        for d in sorted(SESSIONS.iterdir(), reverse=True):
            manifest = d / "manifest.jsonl"
            if not manifest.exists():
                continue
            rows = _read_jsonl(manifest)
            wers = [r["wer"] for r in rows if r.get("wer") is not None]
            total = sum(float(r.get("duration") or 0) for r in rows)
            items.append({
                "id": d.name,
                "n": len(rows),
                "duration": round(total, 1),
                "wer": round(sum(wers) / len(wers), 4) if wers else None,
                "processing": (d / "progress.jsonl").exists()
                and not any(e.get("event") == "done" for e in _read_jsonl(d / "progress.jsonl")),
            })
    return jsonify(items)


@app.get("/api/session/<sid>")
def api_session(sid: str) -> Response:
    d = SESSIONS / sid
    if not d.exists():
        abort(404)
    rows = _read_jsonl(d / "manifest.jsonl")
    clips = []
    for r in rows:
        preview = d / "preview" / f"{r.get('utt_id', '')}.jpg"
        clips.append({
            **{k: r.get(k) for k in (
                "utt_id", "idx", "start", "end", "duration", "ref", "asr", "hyp",
                "wer", "cer", "subs", "ins", "dels", "ref_words", "ref_source",
                "vsr_seconds", "vsr_frames", "asr_avg_logprob", "split")},
            "video": _rel(REPO_ROOT / r["video"]) if r.get("video") else None,
            "preview": _rel(preview) if preview.exists() else None,
        })
    meta = {}
    if (d / "meta.json").exists():
        meta = json.loads((d / "meta.json").read_text(encoding="utf8"))
    total_ref = sum(c.get("ref_words") or 0 for c in clips)
    edits = sum((c.get("subs") or 0) + (c.get("ins") or 0) + (c.get("dels") or 0) for c in clips)
    summary = {
        "n": len(clips),
        "wer": round(edits / total_ref, 4) if total_ref else None,
        "duration": round(sum(float(c.get("duration") or 0) for c in clips), 1),
        "ref_words": total_ref,
        "vsr_seconds": round(sum(float(c.get("vsr_seconds") or 0) for c in clips), 1),
        "perfect": sum(1 for c in clips if c.get("wer") == 0.0),
        "failed": sum(1 for c in clips if not c.get("hyp")),
    }
    return jsonify({"session": sid, "meta": meta, "summary": summary, "clips": clips})


@app.get("/api/logs/<sid>")
def api_logs(sid: str) -> Response:
    return jsonify(_read_jsonl(SESSIONS / sid / "progress.jsonl")[-400:])


@app.get("/api/system")
def api_system() -> Response:
    try:
        load = Path("/proc/loadavg").read_text().split()[:3]
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            mem[key] = int(value.split()[0])
        total = mem.get("MemTotal", 1) / 1e6
        avail = mem.get("MemAvailable", 0) / 1e6
        return jsonify({"load": [float(x) for x in load], "mem_total": round(total, 1),
                        "mem_used": round(total - avail, 1)})
    except (OSError, ValueError):
        return jsonify({"load": [], "mem_total": 0, "mem_used": 0})


# --------------------------------------------------------------------------- #
# Korpus
# --------------------------------------------------------------------------- #

@app.get("/api/corpus/videos")
def api_corpus_videos() -> Response:
    """Übersicht: pro Quellvideo Clips, Minuten (geschätzt/gemessen), Samples."""
    groups: dict[str, list[list[str]]] = {}
    for parts in _label_rows():
        groups.setdefault(_video_of(Path(parts[1]).name), []).append(parts)

    items = []
    for video, rows in groups.items():
        est = sum(int(float(r[2])) for r in rows) / FPS / 60
        # Nur gecachte Dauern: 2282 ffprobe-Aufrufe haetten den Endpunkt
        # minutenlang blockiert. Gemessen wird auf Knopfdruck (corpus/validate).
        measured = [_durations.get(Path(r[1]).name) for r in rows]
        have = [m for m in measured if m]
        items.append({
            "video": video,
            "clips": len(rows),
            "minutes_est": round(est, 1),
            "minutes_measured": round(sum(have) / 60, 1) if len(have) == len(rows) else None,
            "youtube": f"https://www.youtube.com/watch?v={video}",
            "sample": _clip_text(rows[0])[:120] if rows else "",
            "poster": _poster(_clip_path(rows[0]), f"clip_{Path(rows[0][1]).name}") if rows else None,
        })
    items.sort(key=lambda x: -x["clips"])
    return jsonify(items)


@app.get("/api/corpus")
def api_corpus() -> Response:
    """Clips eines Videos (oder Suche über alles), mit Zuordnung und Dauer."""
    video = request.args.get("video") or ""
    query = (request.args.get("q") or "").lower()
    limit = int(request.args.get("limit", 24))
    offset = int(request.args.get("offset", 0))

    rows = _label_rows()
    if video:
        rows = [r for r in rows if _video_of(Path(r[1]).name) == video]
    if query:
        rows = [
            r for r in rows
            if query in Path(r[1]).name.lower() or query in _video_of(Path(r[1]).name).lower()
            or query in _clip_text(r).lower()
        ]

    page = rows[offset: offset + limit]
    items = []
    for parts in page:
        path = _clip_path(parts)
        name = Path(parts[1]).name
        duration = _duration(name, path)
        items.append({
            "clip": name,
            "video": _video_of(name),
            "file": _rel(path),
            "text": _clip_text(parts),
            "duration": round(duration, 2) if duration else round(int(float(parts[2])) / FPS, 2),
            "tokens": len(parts[3].split()),
            "poster": _poster(path, f"clip_{name}"),
            "youtube": f"https://www.youtube.com/watch?v={_video_of(name)}",
        })

    total_est = sum(int(float(r[2])) for r in rows) / FPS / 60
    return jsonify({
        "total": len(rows), "offset": offset, "limit": limit, "items": items,
        "video": video, "minutes_est": round(total_est, 1),
    })


@app.get("/api/corpus/validate")
def api_corpus_validate() -> Response:
    """Alle Clipdauern messen und gegen die Label-Frames prüfen (cachend)."""
    rows = _label_rows()
    measured = 0.0
    mismatches = []
    for parts in rows:
        name = Path(parts[1]).name
        seconds = _duration(name, _clip_path(parts))
        expected = int(float(parts[2])) / FPS
        measured += seconds
        if seconds and abs(seconds - expected) > 0.6:
            mismatches.append({"clip": name, "expected": round(expected, 2), "measured": round(seconds, 2)})
    (DATA / "clip_durations.json").write_text(json.dumps(_durations, indent=0))
    return jsonify({
        "clips": len(rows),
        "minutes_label": round(sum(int(float(r[2])) for r in rows) / FPS / 60, 2),
        "minutes_measured": round(measured / 60, 2),
        "mismatches": len(mismatches),
        "examples": mismatches[:10],
    })


@app.get("/api/sources")
def api_sources() -> Response:
    """Heruntergeladene Quellvideos inklusive der daraus extrahierten Clips."""
    raw = Path("/home/lo/tmp/multivsr-raw")
    groups: dict[str, list[list[str]]] = {}
    for parts in _label_rows():
        groups.setdefault(_video_of(Path(parts[1]).name), []).append(parts)

    out = []
    if raw.exists():
        for f in sorted(raw.iterdir()):
            if f.suffix.lower() not in (".mkv", ".mp4", ".webm"):
                continue
            video = f.stem.split(".")[0]
            rows = groups.get(video, [])
            measured = [_durations.get(Path(r[1]).name) for r in rows]
            est = sum(int(float(r[2])) for r in rows) / FPS / 60
            out.append({
                "video": video,
                "file": _rel(f),
                "size_mb": round(f.stat().st_size / 1e6, 1),
                "duration_min": round(_probe_duration(f) / 60, 1) if f.stat().st_size > 0 else None,
                "clips": len(rows),
                "clip_minutes": round(sum(m for m in measured if m) / 60, 1)
                if measured and all(measured) else round(est, 1),
                "youtube": f"https://www.youtube.com/watch?v={video}",
                "poster": _poster(f, f"src_{video}", at=20.0),
            })
    return jsonify(out)


_CATALOG: dict | None = None


@app.get("/api/catalog")
def api_catalog() -> Response:
    global _CATALOG
    if _CATALOG is None:
        path = Path("/home/lo/tmp/multivsr_de.csv")
        clips: dict[str, int] = {}
        frames: dict[str, int] = {}
        total_clips = total_frames = 0
        if path.exists():
            with open(path, encoding="utf8") as fh:
                for row in csv.DictReader(fh):
                    vid = row["file_path"].split("/")[0]
                    clips[vid] = clips.get(vid, 0) + 1
                    try:
                        n = int(row["length"])
                    except ValueError:
                        n = 0
                    frames[vid] = frames.get(vid, 0) + n
                    total_clips += 1
                    total_frames += n
        top = sorted(clips.items(), key=lambda kv: -kv[1])[:120]
        _CATALOG = {
            "total_clips": total_clips,
            "total_hours": round(total_frames / FPS / 3600, 1),
            "total_videos": len(clips),
            "top": [{"video": v, "clips": n, "minutes": round(frames.get(v, 0) / FPS / 60, 1)} for v, n in top],
        }
    return jsonify(_CATALOG)


# --------------------------------------------------------------------------- #
# Remote
# --------------------------------------------------------------------------- #

@app.get("/api/remote")
def api_remote() -> Response:
    cached = _remote_cache.get("remote")
    now = time.time()
    if cached and now - cached[0] < 2.5:
        return jsonify(json.loads(cached[1]))

    cmd = (
        "printf '\\n---GPU\\n'; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,"
        "temperature.gpu,power.draw,clocks.sm --format=csv,noheader,nounits; "
        "printf '\\n---RUN\\n'; pgrep -f enhance.de_train >/dev/null && echo 1 || echo 0; "
        f"printf '\\n---HIST\\n'; cat {REMOTE_REPO}/{REMOTE_EXP}/history.json 2>/dev/null || echo '[]'; "
        f"printf '\\n---LOG\\n'; tail -n 25 {REMOTE_LOG} 2>/dev/null; "
        f"printf '\\n---CKPT\\n'; ls -1 {REMOTE_REPO}/{REMOTE_EXP}/*.pth 2>/dev/null; "
        "printf '\\n---LOAD\\n'; cat /proc/loadavg; free -m | awk '/^Mem:/{print $3, $2}'; "
        "printf '\\n---UPTIME\\n'; uptime -p"
    )
    raw = _ssh(cmd)
    if raw.startswith("__FEHLER__"):
        return jsonify({"online": False, "error": raw.replace("__FEHLER__", "").strip()})

    sections: dict[str, list[str]] = {}
    current = None
    for line in raw.splitlines():
        if line.startswith("---") and line[3:].isalpha():
            current = line[3:]
            sections[current] = []
        elif current:
            sections[current].append(line)

    gpu = None
    if sections.get("GPU") and "," in sections["GPU"][0]:
        p = [x.strip() for x in sections["GPU"][0].split(",")]
        try:
            gpu = {
                "name": p[0], "util": float(p[1]), "mem_used": float(p[2]),
                "mem_total": float(p[3]), "temp": float(p[4]),
                "power": float(p[5]) if p[5].replace(".", "").isdigit() else None,
                "clock": float(p[6]) if p[6].replace(".", "").isdigit() else None,
            }
        except (IndexError, ValueError):
            gpu = None

    try:
        history = json.loads("\n".join(sections.get("HIST", ["[]"])))
    except json.JSONDecodeError:
        history = []

    avg = 0.0
    if history:
        avg = sum(float(e.get("seconds") or 0) for e in history) / len(history)
    done = len(history)
    eta = round(avg * max(0, REMOTE_EPOCHS - done) / 60, 1) if avg else None

    payload = {
        "online": True,
        "host": REMOTE_HOST,
        "gpu": gpu,
        "running": (sections.get("RUN") or ["0"])[0].strip() == "1",
        "history": history,
        "log": [l for l in sections.get("LOG", []) if l.strip() and "Warning" not in l][-18:],
        "checkpoints": [l.strip() for l in sections.get("CKPT", []) if l.strip()],
        "load": (sections.get("LOAD") or [""])[0],
        "uptime": (sections.get("UPTIME") or [""])[0],
        "epochs_total": REMOTE_EPOCHS,
        "eta_minutes": eta,
    }
    _remote_cache["remote"] = (now, json.dumps(payload))
    return jsonify(payload)


@app.get("/files/<path:relpath>")
def files(relpath: str) -> Response:
    target = (REPO_ROOT / relpath).resolve()
    if not str(target).startswith(str(REPO_ROOT.resolve())) or not target.exists():
        abort(404)
    guessed = mimetypes.guess_type(target.name)[0]
    return send_from_directory(target.parent, target.name, conditional=True, mimetype=guessed)


# --------------------------------------------------------------------------- #
# Material-Übersicht: externes Korpus vs. eigene Aufnahmen
# --------------------------------------------------------------------------- #

@app.get("/api/material")
def api_material() -> Response:
    """Gegenüberstellung: was ist verfügbar, was geladen, was verarbeitet, was eigen."""
    cat = _catalog_data()
    rows = _label_rows()
    videos = {_video_of(Path(r[1]).name) for r in rows}
    clip_min = sum(int(float(r[2])) for r in rows) / FPS / 60

    raw_dir = Path("/home/lo/tmp/multivsr-raw")
    downloaded = []
    if raw_dir.exists():
        downloaded = [f.stem.split(".")[0] for f in raw_dir.iterdir()
                      if f.suffix.lower() in (".mkv", ".mp4", ".webm")]
    downloaded_min = 0.0
    for vid in downloaded:
        for f in raw_dir.glob(f"{vid}.*"):
            if f.suffix.lower() in (".mkv", ".mp4", ".webm"):
                downloaded_min += _probe_duration(f) / 60

    sessions = []
    own_utts = 0
    own_min = 0.0
    own_words = 0
    for d in sorted(SESSIONS.iterdir(), reverse=True) if SESSIONS.exists() else []:
        manifest = d / "manifest.jsonl"
        if not manifest.exists():
            continue
        rs = _read_jsonl(manifest)
        dur = sum(float(r.get("duration") or 0) for r in rs) / 60
        words = sum(r.get("ref_words") or 0 for r in rs)
        sessions.append({"id": d.name, "utts": len(rs), "minutes": round(dur, 1), "words": words})
        own_utts += len(rs)
        own_min += dur
        own_words += words

    return jsonify({
        "extern": {
            "available_hours": cat["total_hours"],
            "available_clips": cat["total_clips"],
            "available_videos": cat["total_videos"],
            "downloaded_videos": len(downloaded),
            "downloaded_minutes": round(downloaded_min, 1),
            "processed_videos": len(videos),
            "processed_clips": len(rows),
            "processed_minutes": round(clip_min, 1),
        },
        "eigen": {
            "sessions": sessions,
            "utterances": own_utts,
            "minutes": round(own_min, 2),
            "words": own_words,
        },
        "funnel": [
            {"stage": "verfügbar", "hours": cat["total_hours"], "note": "MultiVSR Deutsch"},
            {"stage": "geladen", "hours": round(downloaded_min / 60, 2), "note": f"{len(downloaded)} Videos"},
            {"stage": "verarbeitet", "hours": round(clip_min / 60, 2), "note": f"{len(rows)} Mundclips"},
            {"stage": "eigene Aufnahmen", "hours": round(own_min / 60, 2), "note": f"{own_utts} Sätze"},
        ],
    })


def _catalog_data() -> dict:
    resp = api_catalog()
    return json.loads(resp.get_data(as_text=True))


INDEX_HTML = r"""<!doctype html>
<html lang="de"><head><meta charset="utf-8">
<title>liprec – Monitoring</title>
<style>
:root{--bg:#1e1e2e;--surface:#313244;--fg:#cdd6f4;--muted:#7f849c;--accent:#89b4fa;--rec:#ff5f5f;--ok:#a6e3a1;--warn:#f9e2af;}
*{box-sizing:border-box}
body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header{display:flex;gap:8px;align-items:center;padding:11px 18px;border-bottom:1px solid var(--surface);position:sticky;top:0;background:var(--bg);z-index:5;flex-wrap:wrap}
h1{font-size:15px;margin:0 12px 0 0;letter-spacing:.08em;text-transform:uppercase}
.pane{padding:7px 18px;border-radius:999px;background:var(--surface);border:1px solid transparent;color:var(--muted);cursor:pointer;font-weight:600}
.pane.active{background:var(--accent);color:#1e1e2e}
.tab{padding:5px 12px;border-radius:999px;border:1px solid transparent;color:var(--muted);cursor:pointer;font-size:13px;background:transparent}
.tab.active{background:var(--surface);color:var(--fg);border-color:var(--accent)}
.badge{padding:2px 8px;border-radius:999px;background:var(--surface);font-size:12px}
.badge.rec{background:var(--rec);color:#1e1e2e;font-weight:700}
.badge.ok{background:var(--ok);color:#1e1e2e;font-weight:700}
main{display:grid;grid-template-columns:250px 1fr;min-height:calc(100vh - 56px)}
aside{border-right:1px solid var(--surface);padding:12px;overflow:auto;max-height:calc(100vh - 56px)}
aside.hidden{display:none}
main.wide{grid-template-columns:1fr}
.sess{padding:9px 10px;border-radius:6px;cursor:pointer;margin-bottom:4px}
.sess:hover{background:var(--surface)}.sess.active{background:var(--surface);outline:1px solid var(--accent)}
.sess small{display:block;color:var(--muted);font-size:11px}
section{padding:16px 20px}
.stats{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px}
.stat{background:var(--surface);border-radius:8px;padding:10px 14px;min-width:110px}
.stat b{display:block;font-size:21px}.stat span{color:var(--muted);font-size:11px;text-transform:uppercase}
.stat.hot b{color:var(--rec)}.stat.cool b{color:var(--ok)}
.clip{display:grid;grid-template-columns:190px 1fr;gap:12px;background:var(--surface);border-radius:8px;padding:10px;margin-bottom:10px}
.clip img{width:100%;border-radius:6px;background:#000;display:block}
.row{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}
.wer{font-weight:700;padding:1px 8px;border-radius:999px;font-size:12px}
.wer.good{background:var(--ok);color:#1e1e2e}.wer.mid{background:var(--warn);color:#1e1e2e}.wer.bad{background:var(--rec);color:#1e1e2e}
.txt{margin:4px 0;font-size:13px}.txt b{display:inline-block;width:38px;color:var(--muted);font-size:11px}
.meta{color:var(--muted);font-size:11px;font-family:ui-monospace,monospace}
pre{font-family:ui-monospace,monospace;font-size:11.5px;background:#11111b;border-radius:8px;padding:12px;max-height:300px;overflow:auto;margin:0}
input,button,select{background:var(--surface);color:var(--fg);border:1px solid #45475a;border-radius:6px;padding:6px 10px;font:inherit}
button{cursor:pointer}button:hover{border-color:var(--accent)}
.pipe{display:flex;gap:8px;margin-bottom:14px}
.pipe div{background:var(--surface);border-radius:999px;padding:4px 12px;font-size:12px;color:var(--muted)}
.pipe div.on{color:#1e1e2e;background:var(--accent);font-weight:700}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:12px}
.card{background:var(--surface);border-radius:8px;padding:10px;font-size:12px}
.card img{width:100%;border-radius:6px;margin-bottom:6px;background:#000}
a{color:var(--accent)}
table{width:100%;border-collapse:collapse;font-size:12px}
td,th{padding:5px 8px;border-bottom:1px solid #45475a;text-align:left}
.bar{height:8px;border-radius:4px;background:#45475a;overflow:hidden;margin-top:6px}
.bar>i{display:block;height:100%;background:var(--accent)}
.bar.hot>i{background:var(--rec)}
.split{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:1000px){.split{grid-template-columns:1fr}}
.vlist div{padding:7px 9px;border-radius:6px;cursor:pointer;font-size:12.5px}
.vlist div:hover{background:var(--surface)}
.vlist div.active{background:var(--surface);outline:1px solid var(--accent)}
.vlist small{display:block;color:var(--muted);font-size:11px}
</style></head><body>
<header>
  <h1>liprec monitoring</h1>
  <button class="pane active" data-pane="local" onclick="setPane('local')">Lokal</button>
  <button class="pane" data-pane="remote" onclick="setPane('remote')">Remote · 3070</button>
  <span id="subtabs">
    <button class="tab active" data-view="sessions" onclick="setView('sessions')">Sessions</button>
    <button class="tab" data-view="corpus" onclick="setView('corpus')">Trainingskorpus</button>
    <button class="tab" data-view="material" onclick="setView('material')">Material</button>
  </span>
  <span class="badge" id="state">bereit</span>
</header>
<main id="main">
  <aside id="side"><div id="sessions"></div></aside>
  <section id="content"></section>
</main>
<script>
let PANE='local', VIEW='sessions', CURRENT=null, CLIPS=[], VIDEOS=[], VSELECT='', VQ='', VOFFSET=0;
const fmt=(v,d=1)=>v==null?'–':Number(v).toFixed(d);
const werClass=w=>w==null?'':(w<0.15?'good':w<0.4?'mid':'bad');
const esc=t=>(t||'').replace(/[<>&]/g,c=>({'<':'&lt;','>':'&gt;','&':'&amp;'}[c]));

function setPane(p){PANE=p;
  document.querySelectorAll('.pane').forEach(b=>b.classList.toggle('active',b.dataset.pane===p));
  document.getElementById('subtabs').style.display=p==='local'?'inline':'none';
  render();}
function setView(v){VIEW=v;VQ='';VOFFSET=0;
  document.querySelectorAll('.tab').forEach(b=>b.classList.toggle('active',b.dataset.view===v));
  document.getElementById('side').classList.toggle('hidden', v!=='sessions');
  document.getElementById('main').classList.toggle('wide', v!=='sessions');
  render();}
async function render(){
  if(PANE==='remote') return renderRemote();
  if(VIEW==='sessions') return renderSessions();
  if(VIEW==='corpus') return renderCorpus();
  return renderMaterial();
}

/* ---------------- REMOTE ---------------- */
async function renderRemote(){
  const d=await(await fetch('/api/remote')).json();
  const c=document.getElementById('content');
  if(!d.online){c.innerHTML=`<div class="stats"><div class="stat"><b>offline</b><span>3070</span></div></div><pre>${esc(d.error||'')}</pre>`;return;}
  const g=d.gpu||{}, h=d.history||[], last=h[h.length-1]||{};
  const ep=h.length, tot=d.epochs_total||30;
  const tmp=g.temp==null?'':(g.temp>=82?'hot':(g.temp<65?'cool':''));
  c.innerHTML=`
   <div class="row" style="margin-bottom:12px"><b style="font-size:15px">${g.name||'GPU'}</b>
     <span class="badge ${d.running?'rec':'ok'}">${d.running?'Training läuft':'kein Training'}</span>
     <span class="meta">${esc(d.host)} · ${esc(d.uptime||'')} · ETA ${d.eta_minutes==null?'–':fmt(d.eta_minutes,0)+' min'}</span></div>
   <div class="stats">
     <div class="stat"><b>${fmt(g.util,0)} %</b><span>GPU-Auslastung</span><div class="bar"><i style="width:${g.util||0}%"></i></div></div>
     <div class="stat"><b>${fmt((g.mem_used||0)/1024,1)} / ${fmt((g.mem_total||0)/1024,1)} GB</b><span>VRAM</span><div class="bar"><i style="width:${g.mem_used&&g.mem_total?g.mem_used/g.mem_total*100:0}%"></i></div></div>
     <div class="stat ${tmp}"><b>${fmt(g.temp,0)} °C</b><span>Temperatur</span><div class="bar ${g.temp>=82?'hot':''}"><i style="width:${g.temp?Math.min(100,g.temp/95*100):0}%"></i></div></div>
     <div class="stat"><b>${fmt(g.power,0)} W</b><span>Leistung</span></div>
     <div class="stat"><b>${fmt(g.clock,0)} MHz</b><span>Takt</span></div>
     <div class="stat"><b>${ep} / ${tot}</b><span>Epochen</span><div class="bar"><i style="width:${ep/tot*100}%"></i></div></div>
   </div>
   <div class="split">
     <div>
       <h3 style="font-size:13px;color:var(--muted)">Epochen</h3>
       <table><tr><th>#</th><th>Loss</th><th>CTC</th><th>ATT</th><th>Acc</th><th>val-WER</th><th>Dauer</th></tr>
       ${h.map(e=>`<tr><td>${e.epoch}</td><td>${fmt(e.loss,1)}</td><td>${fmt(e.loss_ctc,1)}</td><td>${fmt(e.loss_att,1)}</td>
         <td>${fmt(e.acc*100,1)} %</td><td>${e.val_wer==null?'–':fmt(e.val_wer*100,1)+' %'}</td><td>${fmt(e.seconds,0)} s</td></tr>`).join('')||'<tr><td colspan="7">noch keine Epoche fertig</td></tr>'}
       </table>
       <h3 style="font-size:13px;color:var(--muted);margin-top:14px">Validierungsbeispiele (letzte Epoche)</h3>
       ${(last.val_samples||[]).map(s=>`<div class="txt"><b>REF</b>${esc(s.ref)}</div><div class="txt"><b>VSR</b>${esc(s.hyp)}</div>`).join('')||'<div class="meta">noch keine Validierung</div>'}
     </div>
     <div>
       <h3 style="font-size:13px;color:var(--muted)">Trainings-Log (live)</h3>
       <pre>${esc((d.log||[]).join('\n'))||'kein Log'}</pre>
       <h3 style="font-size:13px;color:var(--muted);margin-top:12px">Checkpoints</h3>
       <div class="meta">${(d.checkpoints||[]).map(esc).join('<br>')||'noch keine'}</div>
     </div>
   </div>`;
}

/* ---------------- SESSIONS ---------------- */
async function renderSessions(){
  const sys=await(await fetch('/api/system')).json();
  const S=await(await fetch('/api/sessions')).json();
  document.getElementById('sessions').innerHTML=S.map(s=>`<div class="sess ${s.id===CURRENT?'active':''}" onclick="openSession('${s.id}')">
    <div>${s.id}</div><small>${s.n} Sätze · ${fmt(s.duration)} s · WER ${s.wer==null?'–':fmt(s.wer*100)+' %'}</small></div>`).join('')||'<small>keine Aufnahmen</small>';
  document.getElementById('state').textContent='lokal · load '+((sys.load||[]).join(' ')||'–');
  if(!CURRENT&&S.length) return openSession(S[0].id);
  if(CURRENT) await loadSession(CURRENT);
}
async function openSession(id){CURRENT=id;await renderSessions();await loadLogs(id);}
async function loadSession(id){
  const d=await(await fetch('/api/session/'+id)).json();CLIPS=d.clips;const s=d.summary;
  document.getElementById('content').innerHTML=`
    <div class="stats">${[['Sätze',s.n],['Dauer',fmt(s.duration)+' s'],['WER',s.wer==null?'–':fmt(s.wer*100)+' %'],['perfekt',s.perfect],['leer',s.failed],['VSR-Zeit',fmt(s.vsr_seconds)+' s']]
      .map(([k,v])=>`<div class="stat"><b>${v}</b><span>${k}</span></div>`).join('')}</div>
    <div class="pipe" id="pipe"></div><div id="clips"></div>`;
  renderClips();
}
function renderClips(){
  document.getElementById('clips').innerHTML=CLIPS.map(c=>`
    <div class="clip"><div>${c.preview?`<img src="/files/${c.preview}">`:''}</div>
      <div><div class="row"><b>${c.utt_id}</b>
        <span class="wer ${werClass(c.wer)}">WER ${c.wer==null?'–':fmt(c.wer*100,0)+' %'}</span>
        <span class="badge">${fmt(c.duration)} s</span></div>
        <div class="txt"><b>REF</b>${esc(c.ref)}</div>
        <div class="txt"><b>ASR</b>${esc(c.asr)||'<i style="color:#7f849c">leer</i>'}</div>
        <div class="txt"><b>VSR</b>${esc(c.hyp)||'<i style="color:#7f849c">leer</i>'}</div>
        <div class="meta">${fmt(c.start,2)}–${fmt(c.end,2)} s · Frames ${c.vsr_frames||'–'} · S ${c.subs??0} I ${c.ins??0} D ${c.dels??0}</div>
      </div></div>`).join('')||'<small>keine Sätze</small>';
}
async function loadLogs(id){
  const ev=await(await fetch('/api/logs/'+id)).json();
  const last=[...ev].reverse().find(e=>['step','utterance','done'].includes(e.event));
  const step=last?(last.step||(last.event==='done'?'fertig':last.event)):'';
  const p=document.getElementById('pipe');
  if(p)p.innerHTML=['clips','asr','mouth','vsr'].map(s=>`<div class="${s===step?'on':''}">${s}</div>`).join('');
}

/* ---------------- KORPUS (nach Video gruppiert) ---------------- */
async function renderCorpus(){
  const vids=await(await fetch('/api/corpus/videos')).json();
  VIDEOS=vids;
  if(!VSELECT&&vids.length) VSELECT=vids[0].video;
  document.getElementById('sessions').innerHTML=`<div class="vlist">
    <input placeholder="Video oder Text filtern" style="width:100%;margin-bottom:8px" oninput="VQ=this.value.toLowerCase();renderCorpusList()">
    <div id="vlist"></div></div>`;
  document.getElementById('main').classList.remove('wide');
  document.getElementById('side').classList.remove('hidden');
  renderCorpusList();
  await loadVideoClips();
}
function renderCorpusList(){
  const list=VIDEOS.filter(v=>!VQ||v.video.toLowerCase().includes(VQ)||(v.sample||'').toLowerCase().includes(VQ));
  document.getElementById('vlist').innerHTML=list.map(v=>`
    <div class="${v.video===VSELECT?'active':''}" onclick="VSELECT='${v.video}';VOFFSET=0;renderCorpusList();loadVideoClips()">
      ${v.video}<small>${v.clips} Clips · ${fmt(v.minutes_measured??v.minutes_est)} min</small></div>`).join('')||'<small>kein Treffer</small>';
}
async function loadVideoClips(){
  const d=await(await fetch(`/api/corpus?video=${encodeURIComponent(VSELECT)}&limit=24&offset=${VOFFSET}`)).json();
  document.getElementById('content').innerHTML=`
    <div class="row" style="margin-bottom:10px"><b style="font-size:15px">${d.video}</b>
      <a href="https://www.youtube.com/watch?v=${d.video}" target="_blank">Quelle auf YouTube</a>
      <span class="meta">${d.total} Clips · ${fmt(d.minutes_est)} min (aus Labels)</span></div>
    <div class="grid">${d.items.map(c=>`<div class="card">
      ${c.poster?`<img src="/files/${c.poster}">`:''}
      <div class="row"><b>${c.clip}</b></div>
      <div class="txt" style="margin-top:4px">${esc(c.text)}</div>
      <div class="meta">${fmt(c.duration)} s · ${c.tokens} Tokens</div></div>`).join('')}</div>
    <div style="margin-top:14px;display:flex;gap:10px;align-items:center">
      <button onclick="VOFFSET=Math.max(0,VOFFSET-24);loadVideoClips()">◀ zurück</button>
      <span class="meta">${d.offset+1}–${Math.min(d.offset+d.limit,d.total)} von ${d.total}</span>
      <button onclick="VOFFSET+=24;loadVideoClips()">weiter ▶</button></div>`;
}

/* ---------------- MATERIAL ---------------- */
let SRC=[];
async function renderMaterial(){
  const d=await(await fetch('/api/material')).json();
  SRC=await(await fetch('/api/sources')).json();
  const e=d.extern, o=d.eigen;
  const maxH=Math.max(...d.funnel.map(f=>f.hours),0.001);
  document.getElementById('content').innerHTML=`
   <div class="split">
     <div>
       <h3 style="font-size:13px;color:var(--muted)">Externes Material · MultiVSR Deutsch</h3>
       <div class="stats">
         <div class="stat"><b>${fmt(e.available_hours,0)} h</b><span>verfügbar</span></div>
         <div class="stat"><b>${e.available_clips}</b><span>clips</span></div>
         <div class="stat"><b>${e.available_videos}</b><span>videos im katalog</span></div>
       </div>
       <div class="stats">
         <div class="stat"><b>${e.downloaded_videos}</b><span>geladen</span></div>
         <div class="stat"><b>${fmt(e.downloaded_minutes,0)} min</b><span>videomaterial</span></div>
         <div class="stat"><b>${e.processed_clips}</b><span>mundclips</span></div>
         <div class="stat"><b>${fmt(e.processed_minutes,0)} min</b><span>verarbeitet</span></div>
       </div>
     </div>
     <div>
       <h3 style="font-size:13px;color:var(--muted)">Eigenes Material · Aufnahmen</h3>
       <div class="stats">
         <div class="stat"><b>${o.sessions.length}</b><span>sessions</span></div>
         <div class="stat"><b>${o.utterances}</b><span>sätze</span></div>
         <div class="stat"><b>${fmt(o.minutes)} min</b><span>audio</span></div>
         <div class="stat"><b>${o.words}</b><span>wörter</span></div>
       </div>
       <table><tr><th>Session</th><th>Sätze</th><th>Minuten</th><th>Wörter</th></tr>
       ${o.sessions.map(s=>`<tr><td>${s.id}</td><td>${s.utts}</td><td>${fmt(s.minutes)}</td><td>${s.words}</td></tr>`).join('')||'<tr><td colspan="4">noch keine</td></tr>'}
       </table>
     </div>
   </div>
   <h3 style="font-size:13px;color:var(--muted);margin-top:18px">Datenfluss</h3>
   ${d.funnel.map(f=>`<div style="margin-bottom:8px">
      <div class="row"><b>${f.stage}</b><span class="meta">${fmt(f.hours,2)} h · ${esc(f.note)}</span></div>
      <div class="bar"><i style="width:${Math.max(0.5,f.hours/maxH*100)}%"></i></div></div>`).join('')}
   <h3 style="font-size:13px;color:var(--muted);margin-top:18px">Geladene Quellvideos</h3>
   <table><tr><th>Video</th><th>Länge</th><th>Clips</th><th>Clip-Minuten</th><th></th></tr>
   ${SRC.map(v=>`<tr><td><a href="${v.youtube}" target="_blank">${v.video}</a></td>
      <td>${fmt(v.duration_min)} min</td><td>${v.clips}</td><td>${fmt(v.clip_minutes)} min</td>
      <td><button onclick="jumpToVideo('${v.video}')">Clips ansehen</button></td></tr>`).join('')}
   </table>
   <p class="meta">Externes Material trainiert das Grundmodell, eigene Aufnahmen kommen als Anpassung (LoRA) obendrauf – und ein Teil bleibt als Prüfset reserviert.</p>
   <button onclick="validateCorpus(this)">Minuten aus den Videodateien nachmessen</button>
   <div id="validation" class="meta" style="margin-top:8px"></div>`;
}
async function validateCorpus(btn){
  btn.disabled=true; btn.textContent='messe … (kann eine Minute dauern)';
  const d=await(await fetch('/api/corpus/validate')).json();
  document.getElementById('validation').innerHTML=`
    <b>${d.clips}</b> Clips · Labels: <b>${d.minutes_label} min</b> · gemessen: <b>${d.minutes_measured} min</b> ·
    Abweichungen &gt; 0,6 s: <b>${d.mismatches}</b>` +
    (d.examples||[]).map(x=>`<div>${x.clip}: erwartet ${x.expected}s, gemessen ${x.measured}s</div>`).join('');
  btn.disabled=false; btn.textContent='Minuten aus den Videodateien nachmessen';
}

function jumpToVideo(v){VSELECT=v;VOFFSET=0;setView('corpus');}
const HASH=location.hash.replace('#','');
if(HASH==='remote'){setPane('remote');}
else {setPane('local'); if(['sessions','corpus','material'].includes(HASH)) setView(HASH);}
setInterval(()=>{ if(PANE==='remote') renderRemote();
  else if(VIEW==='sessions'&&CURRENT) loadSession(CURRENT); },4000);
</script></body></html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    _load_duration_cache()
    print(f"Monitoring: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
