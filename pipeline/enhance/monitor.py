"""Lokales Monitoring fuer Aufnahmen, Verarbeitung und Korpus.

    python -m enhance.monitor --port 8765

Zeigt im Browser:
* alle Sessions mit Kennzahlen (Utterances, Dauer, WER),
* jeden Clip mit Video, Mund-Crop-Vorschau, Referenz, ASR-Text, VSR-Hypothese,
  WER, Dauer und Rechenzeit,
* das Ereignis-Log (progress.jsonl) mit Zeitstempeln,
* den Trainingskorpus (MultiVSR) mit Metadaten.

Bewusst ein Webserver statt GUI: Videos lassen sich so direkt abspielen und die
Liste bleibt scrollbar, auch bei tausenden Clips.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_from_directory

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "data"
SESSIONS = DATA / "sessions"

app = Flask(__name__, static_folder=None)

# Remote-Trainingsrechner (VM mit durchgereichter 3070)
import os as _os
import subprocess as _sp
import time as _time

REMOTE_HOST = _os.environ.get("AVSR_REMOTE_HOST", "root@172.29.20.124")
REMOTE_KEY = _os.environ.get("AVSR_REMOTE_KEY", "/home/lo/.ssh/id_ed25519_pve")
REMOTE_REPO = _os.environ.get("AVSR_REMOTE_REPO", "/root/auto_avsr_enhanced")
REMOTE_EXP = _os.environ.get("AVSR_REMOTE_EXP", "exp/gpu_run1")
REMOTE_LOG = _os.environ.get("AVSR_REMOTE_LOG", "/root/train_gpu1.log")

_remote_cache: dict[str, tuple[float, str]] = {}


def _ssh(command: str, timeout: float = 10.0) -> str:
    """Ein Kommando auf dem Trainingsrechner ausführen (BatchMode, ohne Prompt)."""
    try:
        res = _sp.run(
            ["ssh", "-i", REMOTE_KEY, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
             "-o", "StrictHostKeyChecking=accept-new", "-o", f"ConnectTimeout={int(timeout)}",
             REMOTE_HOST, command],
            capture_output=True, text=True, timeout=timeout + 5,
        )
        return res.stdout if res.returncode == 0 else f"__FEHLER__ {res.stderr.strip()[:300]}"
    except (_sp.SubprocessError, OSError) as exc:
        return f"__FEHLER__ {type(exc).__name__}: {exc}"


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


def _text_for(parts: list[str]) -> str:
    p = DATA / parts[0] / parts[1].replace("cstm_video_seg24s", "cstm_text_seg24s").replace(".mp4", ".txt")
    try:
        return p.read_text(encoding="utf8")
    except OSError:
        return ""


def _rel(path: Path) -> str | None:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return None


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
            items.append(
                {
                    "id": d.name,
                    "n": len(rows),
                    "duration": round(total, 1),
                    "wer": round(sum(wers) / len(wers), 4) if wers else None,
                    "has_preview": (d / "preview").exists(),
                    "processing": (d / "progress.jsonl").exists()
                    and not any(e.get("event") == "done" for e in _read_jsonl(d / "progress.jsonl")),
                }
            )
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
        clips.append(
            {
                **{k: r.get(k) for k in (
                    "utt_id", "idx", "start", "end", "duration", "ref", "asr", "hyp",
                    "wer", "cer", "subs", "ins", "dels", "ref_words", "ref_source",
                    "vsr_seconds", "vsr_frames", "asr_avg_logprob", "split",
                )},
                "video": _rel(REPO_ROOT / r["video"]) if r.get("video") else None,
                "audio": _rel(REPO_ROOT / r["audio"]) if r.get("audio") else None,
                "preview": _rel(preview) if preview.exists() else None,
            }
        )
    meta = {}
    if (d / "meta.json").exists():
        meta = json.loads((d / "meta.json").read_text(encoding="utf8"))
    wers = [c["wer"] for c in clips if c.get("wer") is not None]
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
    events = _read_jsonl(SESSIONS / sid / "progress.jsonl")
    return jsonify(events[-400:])


_CATALOG: dict | None = None


def _catalog() -> dict:
    """Einmalig den kompletten deutschen MultiVSR-Katalog einlesen."""
    global _CATALOG
    if _CATALOG is not None:
        return _CATALOG
    path = Path("/home/lo/tmp/multivsr_de.csv")
    clips_per_video: dict[str, int] = {}
    frames_per_video: dict[str, int] = {}
    total_clips = 0
    total_frames = 0
    if path.exists():
        import csv as _csv

        with open(path, encoding="utf8") as fh:
            for row in _csv.DictReader(fh):
                vid = row["file_path"].split("/")[0]
                clips_per_video[vid] = clips_per_video.get(vid, 0) + 1
                try:
                    frames = int(row["length"])
                except ValueError:
                    frames = 0
                frames_per_video[vid] = frames_per_video.get(vid, 0) + frames
                total_clips += 1
                total_frames += frames
    top = sorted(clips_per_video.items(), key=lambda kv: -kv[1])[:300]
    _CATALOG = {
        "available": path.exists(),
        "total_clips": total_clips,
        "total_hours": round(total_frames / 25 / 3600, 1),
        "total_videos": len(clips_per_video),
        "top": [
            {"video": vid, "clips": n, "minutes": round(frames_per_video.get(vid, 0) / 25 / 60, 1)}
            for vid, n in top
        ],
    }
    return _CATALOG


@app.get("/api/catalog")
def api_catalog() -> Response:
    cat = _catalog()
    return jsonify({**cat, "top": cat["top"][:120]})


@app.get("/api/sources")
def api_sources() -> Response:
    """Heruntergeladene Originalvideos mit Anzahl extrahierter Clips."""
    import subprocess

    raw = Path("/home/lo/tmp/multivsr-raw")
    counts: dict[str, int] = {}
    labels = DATA / "labels" / "all.csv"
    if labels.exists():
        with open(labels, encoding="utf8") as fh:
            for line in fh:
                parts = line.split(",")
                if len(parts) > 1:
                    name = Path(parts[1]).name
                    vid = name.rsplit("_", 1)[0]
                    counts[vid] = counts.get(vid, 0) + 1
    out = []
    if raw.exists():
        for f in sorted(raw.iterdir()):
            if f.suffix.lower() not in (".mkv", ".mp4", ".webm"):
                continue
            vid = f.stem.split(".")[0]
            duration = None
            try:
                duration = float(
                    subprocess.run(
                        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                         "-of", "default=noprint_wrappers=1:nokey=1", str(f)],
                        capture_output=True, text=True, timeout=15,
                    ).stdout.strip() or 0
                )
            except (ValueError, subprocess.SubprocessError):
                pass
            out.append(
                {
                    "video": vid,
                    "file": _rel(f),
                    "size_mb": round(f.stat().st_size / 1e6, 1),
                    "duration": round(duration / 60, 1) if duration else None,
                    "clips": counts.get(vid, 0),
                    "youtube": f"https://www.youtube.com/watch?v={vid}",
                }
            )
    return jsonify(out)


@app.get("/api/remote")
def api_remote() -> Response:
    """GPU-Auslastung, Temperatur und Trainingsfortschritt der 3070-VM."""
    cache_key = "remote"
    now = _time.time()
    cached = _remote_cache.get(cache_key)
    if cached and now - cached[0] < 2.5:
        return jsonify(json.loads(cached[1]))

    # Jede Marke beginnt mit einem Zeilenumbruch: Dateien ohne abschliessendes
    # Newline (z. B. history.json) wuerden die Marke sonst an die letzte Zeile
    # kleben und der Abschnitt waere unlesbar.
    cmd = (
        "printf '\\n---GPU\\n'; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,"
        'temperature.gpu,power.draw,clocks.sm --format=csv,noheader,nounits; '
        "printf '\\n---RUN\\n'; pgrep -f enhance.de_train >/dev/null && echo 1 || echo 0; "
        f"printf '\\n---HIST\\n'; cat {REMOTE_REPO}/{REMOTE_EXP}/history.json 2>/dev/null || echo '[]'; "
        f"printf '\\n---LOG\\n'; tail -n 25 {REMOTE_LOG} 2>/dev/null; "
        f"printf '\\n---CKPT\\n'; ls -1 {REMOTE_REPO}/{REMOTE_EXP}/*.pth 2>/dev/null; "
        "printf '\\n---LOAD\\n'; cat /proc/loadavg; free -m | awk '/^Mem:/{print $3, $2}'; "
        "printf '\\n---UPTIME\\n'; uptime -p"
    )
    raw = _ssh(cmd)
    if raw.startswith("__FEHLER__"):
        payload = {"online": False, "error": raw.replace("__FEHLER__", "").strip()}
        return jsonify(payload)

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
        parts = [p.strip() for p in sections["GPU"][0].split(",")]
        try:
            gpu = {
                "name": parts[0],
                "util": float(parts[1]),
                "mem_used": float(parts[2]),
                "mem_total": float(parts[3]),
                "temp": float(parts[4]),
                "power": float(parts[5]) if parts[5].replace(".", "").isdigit() else None,
                "clock": float(parts[6]) if parts[6].replace(".", "").isdigit() else None,
            }
        except (IndexError, ValueError):
            gpu = None

    try:
        history = json.loads("\n".join(sections.get("HIST", ["[]"])))
    except json.JSONDecodeError:
        history = []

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
    }
    _remote_cache[cache_key] = (now, json.dumps(payload))
    return jsonify(payload)


@app.get("/api/system")
def api_system() -> Response:
    """Lokaler Rechner: Last und Speicher."""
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


@app.get("/api/corpus")
def api_corpus() -> Response:
    labels = DATA / "labels" / "all.csv"
    summary_file = DATA / "build_summary.json"
    summary = json.loads(summary_file.read_text()) if summary_file.exists() else {}
    rows = []
    if labels.exists():
        with open(labels, encoding="utf8") as fh:
            for line in fh:
                parts = [p.strip() for p in line.strip().split(",")]
                if len(parts) >= 4:
                    rows.append(parts)
    query = (request.args.get("q") or "").lower()
    limit = int(request.args.get("limit", 30))
    offset = int(request.args.get("offset", 0))
    if query:
        rows = [
            r for r in rows
            if query in (Path(r[1]).name.lower()) or query in _text_for(r).lower()
        ]
    page = rows[offset : offset + limit]
    items = []
    for parts in page:
        vid = DATA / parts[0] / parts[1]
        text_path = DATA / parts[0] / parts[1].replace("cstm_video_seg24s", "cstm_text_seg24s").replace(".mp4", ".txt")
        items.append(
            {
                "clip": Path(parts[1]).name,
                "video": _rel(vid),
                "text": text_path.read_text(encoding="utf8").strip() if text_path.exists() else "",
                "frames": int(float(parts[2])),
                "tokens": len(parts[3].split()),
            }
        )
    return jsonify({"summary": summary, "total": len(rows), "offset": offset,
                    "limit": limit, "items": items})


@app.get("/files/<path:relpath>")
def files(relpath: str) -> Response:
    target = (REPO_ROOT / relpath).resolve()
    if not str(target).startswith(str(REPO_ROOT.resolve())) or not target.exists():
        abort(404)
    return send_from_directory(target.parent, target.name, conditional=True)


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
.tab{padding:5px 12px;border-radius:999px;background:transparent;border:1px solid transparent;color:var(--muted);cursor:pointer;font-size:13px}
.tab.active{background:var(--surface);color:var(--fg);border-color:var(--accent)}
.badge{padding:2px 8px;border-radius:999px;background:var(--surface);font-size:12px}
.badge.rec{background:var(--rec);color:#1e1e2e;font-weight:700}
.badge.ok{background:var(--ok);color:#1e1e2e;font-weight:700}
main{display:grid;grid-template-columns:240px 1fr;min-height:calc(100vh - 56px)}
aside{border-right:1px solid var(--surface);padding:12px;overflow:auto;max-height:calc(100vh - 56px)}
aside.hidden{display:none}
main.wide{grid-template-columns:1fr}
.sess{padding:9px 10px;border-radius:6px;cursor:pointer;margin-bottom:4px}
.sess:hover{background:var(--surface)}.sess.active{background:var(--surface);outline:1px solid var(--accent)}
.sess small{display:block;color:var(--muted);font-size:11px}
section{padding:16px 20px}
.stats{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px}
.stat{background:var(--surface);border-radius:8px;padding:10px 14px;min-width:110px}
.stat b{display:block;font-size:22px}.stat span{color:var(--muted);font-size:11px;text-transform:uppercase}
.stat.hot b{color:var(--rec)}.stat.cool b{color:var(--ok)}
.clip{display:grid;grid-template-columns:300px 1fr;gap:14px;background:var(--surface);border-radius:8px;padding:12px;margin-bottom:12px}
.clip img,.clip video{width:100%;border-radius:6px;background:#000}
.row{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}
.wer{font-weight:700;padding:1px 8px;border-radius:999px;font-size:12px}
.wer.good{background:var(--ok);color:#1e1e2e}.wer.mid{background:var(--warn);color:#1e1e2e}.wer.bad{background:var(--rec);color:#1e1e2e}
.txt{margin:4px 0;font-size:13px}.txt b{display:inline-block;width:38px;color:var(--muted);font-size:11px}
.meta{color:var(--muted);font-size:11px;font-family:ui-monospace,monospace}
pre{font-family:ui-monospace,monospace;font-size:11.5px;background:#11111b;border-radius:8px;padding:12px;max-height:340px;overflow:auto;margin:0}
input,button{background:var(--surface);color:var(--fg);border:1px solid #45475a;border-radius:6px;padding:6px 10px;font:inherit}
button{cursor:pointer}button:hover{border-color:var(--accent)}
.pipe{display:flex;gap:8px;margin-bottom:14px}
.pipe div{background:var(--surface);border-radius:999px;padding:4px 12px;font-size:12px;color:var(--muted)}
.pipe div.on{color:#1e1e2e;background:var(--accent);font-weight:700}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}
.card{background:var(--surface);border-radius:8px;padding:10px;font-size:12px}
.card video{width:100%;border-radius:6px;margin-bottom:6px}
a{color:var(--accent)}
table{width:100%;border-collapse:collapse;font-size:12px}
td,th{padding:5px 8px;border-bottom:1px solid #45475a;text-align:left}
.bar{height:8px;border-radius:4px;background:#45475a;overflow:hidden;margin-top:6px}
.bar>i{display:block;height:100%;background:var(--accent)}
.bar.hot>i{background:var(--rec)}
.split{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:1000px){.split{grid-template-columns:1fr}}
</style></head><body>
<header>
  <h1>liprec monitoring</h1>
  <button class="pane active" data-pane="local" onclick="setPane('local')">Lokal</button>
  <button class="pane" data-pane="remote" onclick="setPane('remote')">Remote · 3070</button>
  <span id="subtabs">
    <button class="tab active" data-view="sessions" onclick="setView('sessions')">Sessions</button>
    <button class="tab" data-view="corpus" onclick="setView('corpus')">Trainingskorpus</button>
    <button class="tab" data-view="sources" onclick="setView('sources')">Downloads</button>
    <button class="tab" data-view="catalog" onclick="setView('catalog')">Katalog</button>
  </span>
  <span class="badge" id="state">bereit</span>
  <input id="q" placeholder="suchen …" oninput="onSearch()" style="margin-left:auto;width:200px">
</header>
<main id="main">
  <aside id="side"><div id="sessions"></div></aside>
  <section id="content"></section>
</main>
<script>
let PANE='local', VIEW='sessions', CURRENT=null, CLIPS=[], SEARCH='', COFFSET=0;
const fmt=(v,d=1)=>v==null?'–':Number(v).toFixed(d);
const werClass=w=>w==null?'':(w<0.15?'good':w<0.4?'mid':'bad');
const esc=t=>(t||'').replace(/[<>&]/g,c=>({'<':'&lt;','>':'&gt;','&':'&amp;'}[c]));

function setPane(p){PANE=p;
  document.querySelectorAll('.pane').forEach(b=>b.classList.toggle('active',b.dataset.pane===p));
  document.getElementById('subtabs').style.display = p==='local'?'inline':'none';
  const q=document.getElementById('q'); q.style.display = p==='local'?'inline':'none';
  document.getElementById('side').classList.toggle('hidden', p!=='local' || VIEW!=='sessions');
  document.getElementById('main').classList.toggle('wide', p!=='local' || VIEW!=='sessions');
  render();}
function setView(v){VIEW=v;SEARCH='';COFFSET=0;
  document.querySelectorAll('.tab').forEach(b=>b.classList.toggle('active',b.dataset.view===v));
  document.getElementById('side').classList.toggle('hidden', v!=='sessions');
  document.getElementById('main').classList.toggle('wide', v!=='sessions');
  render();}
function onSearch(){SEARCH=document.getElementById('q').value.toLowerCase();COFFSET=0;
  if(PANE==='local'&&VIEW==='sessions')renderClips();else render();}

async function render(){
  if(PANE==='remote') return renderRemote();
  if(VIEW==='sessions') return renderSessions();
  if(VIEW==='corpus') return renderCorpus();
  if(VIEW==='sources') return renderSources();
  return renderCatalog();
}

/* ---------- REMOTE (3070) ---------- */
async function renderRemote(){
  const d = await (await fetch('/api/remote')).json();
  const c = document.getElementById('content');
  if(!d.online){
    c.innerHTML=`<div class="stats"><div class="stat"><b>offline</b><span>3070-vm</span></div></div>
      <pre>${esc(d.error||'nicht erreichbar')}</pre>`;
    return;
  }
  const g=d.gpu||{};
  const last=(d.history||[]).slice(-1)[0]||{};
  const ep=(d.history||[]).length;
  const total=30;
  const tmpColor = g.temp==null?'':(g.temp>=82?'hot':(g.temp<65?'cool':''));
  const utilColor = g.util==null?'':(g.util>85?'':'');
  c.innerHTML=`
   <div class="row" style="margin-bottom:12px">
     <b style="font-size:15px">${g.name||'GPU'}</b>
     <span class="badge ${d.running?'rec':'ok'}">${d.running?'Training läuft':'kein Training'}</span>
     <span class="meta">${esc(d.host)} · ${esc(d.uptime||'')}</span>
   </div>

   <div class="stats">
     <div class="stat"><b>${g.util==null?'–':fmt(g.util,0)+' %'}</b><span>GPU-Auslastung</span>
       <div class="bar"><i style="width:${g.util||0}%"></i></div></div>
     <div class="stat"><b>${g.mem_used==null?'–':fmt(g.mem_used/1024,1)+' / '+fmt(g.mem_total/1024,1)+' GB'}</b><span>VRAM</span>
       <div class="bar"><i style="width:${g.mem_used&&g.mem_total?(g.mem_used/g.mem_total*100):0}%"></i></div></div>
     <div class="stat ${tmpColor}"><b>${g.temp==null?'–':fmt(g.temp,0)+' °C'}</b><span>Temperatur</span>
       <div class="bar ${g.temp>=82?'hot':''}"><i style="width:${g.temp?Math.min(100,g.temp/95*100):0}%"></i></div></div>
     <div class="stat"><b>${g.power==null?'–':fmt(g.power,0)+' W'}</b><span>Leistung</span></div>
     <div class="stat"><b>${g.clock==null?'–':fmt(g.clock,0)+' MHz'}</b><span>Takt</span></div>
   </div>

   <div class="split">
     <div>
       <h3 style="font-size:13px;color:var(--muted)">Training</h3>
       <div class="stats">
         <div class="stat"><b>${ep} / ${total}</b><span>Epochen</span>
           <div class="bar"><i style="width:${(ep/total*100).toFixed(0)}%"></i></div></div>
         <div class="stat"><b>${last.loss==null?'–':fmt(last.loss,2)}</b><span>Loss</span></div>
         <div class="stat"><b>${last.acc==null?'–':fmt(last.acc*100,1)+' %'}</b><span>Decoder-Acc</span></div>
         <div class="stat"><b>${last.val_wer==null?'–':fmt(last.val_wer*100,1)+' %'}</b><span>val-WER</span></div>
       </div>
       <h3 style="font-size:13px;color:var(--muted)">Checkpoints</h3>
       <div class="meta">${(d.checkpoints||[]).map(esc).join('<br>')||'noch keine'}</div>
       <h3 style="font-size:13px;color:var(--muted);margin-top:14px">VM-Last</h3>
       <div class="meta">load ${esc(d.load||'')}</div>
     </div>
     <div>
       <h3 style="font-size:13px;color:var(--muted)">Trainings-Log (live)</h3>
       <pre>${esc((d.log||[]).join('\n'))||'kein Log'}</pre>
     </div>
   </div>`;
}

/* ---------- LOKAL ---------- */
async function renderSessions(){
  const sys = await (await fetch('/api/system')).json();
  const SESSIONS = await (await fetch('/api/sessions')).json();
  document.getElementById('sessions').innerHTML = SESSIONS.map(s=>`<div class="sess ${s.id===CURRENT?'active':''}" onclick="openSession('${s.id}')">
     <div>${s.id}</div><small>${s.n} Clips · ${fmt(s.duration)} s · WER ${s.wer==null?'–':fmt(s.wer*100)+' %'}</small></div>`).join('')||'<small>keine</small>';
  document.getElementById('state').textContent='lokal · load '+((sys.load||[]).join(' ')||'–');
  if(!CURRENT&&SESSIONS.length) return openSession(SESSIONS[0].id);
  if(CURRENT) await loadSession(CURRENT);
}
async function openSession(id){CURRENT=id;await renderSessions();await loadLogs(id);}
async function loadSession(id){
  const d=await(await fetch('/api/session/'+id)).json();CLIPS=d.clips;const s=d.summary;
  document.getElementById('content').innerHTML=`
    <div class="stats">${[['Clips',s.n],['Dauer',fmt(s.duration)+' s'],['WER',s.wer==null?'–':fmt(s.wer*100)+' %'],['perfekt',s.perfect],['leer',s.failed],['VSR-Zeit',fmt(s.vsr_seconds)+' s']]
      .map(([k,v])=>`<div class="stat"><b>${v}</b><span>${k}</span></div>`).join('')}</div>
    <div class="pipe" id="pipe"></div>
    <div id="clips"></div>
    <h3 style="font-size:13px;color:var(--muted)">Ereignis-Log</h3><div id="log"></div>`;
  renderClips();
}
function renderClips(){
  const list=CLIPS.filter(c=>!SEARCH||JSON.stringify(c).toLowerCase().includes(SEARCH));
  document.getElementById('clips').innerHTML=list.map(c=>`
    <div class="clip"><div>
      ${c.preview?`<img src="/files/${c.preview}" onclick="this.nextElementSibling.style.display='block';this.style.display='none'">`:''}
      ${c.video?`<video controls preload="none" src="/files/${c.video}" style="${c.preview?'display:none':''}"></video>`:''}
      <div class="meta">${c.video||''}</div></div>
      <div><div class="row"><b>${c.utt_id}</b>
        <span class="wer ${werClass(c.wer)}">WER ${c.wer==null?'–':fmt(c.wer*100,0)+' %'}</span>
        <span class="badge">${fmt(c.duration)} s</span><span class="badge">${c.vsr_seconds!=null?fmt(c.vsr_seconds)+' s VSR':''}</span>
        <span class="badge">${c.ref_source||''}</span></div>
        <div class="txt"><b>REF</b>${esc(c.ref)}</div>
        <div class="txt"><b>ASR</b>${c.asr?esc(c.asr):'<i style="color:#7f849c">leer</i>'}</div>
        <div class="txt"><b>VSR</b>${c.hyp?esc(c.hyp):'<i style="color:#7f849c">leer</i>'}</div>
        <div class="meta">${fmt(c.start,2)}–${fmt(c.end,2)} s · Frames ${c.vsr_frames||'–'} · S ${c.subs??0} I ${c.ins??0} D ${c.dels??0}</div>
      </div></div>`).join('')||'<small>keine Clips</small>';
}
async function loadLogs(id){
  const ev=await(await fetch('/api/logs/'+id)).json();
  const last=[...ev].reverse().find(e=>['step','utterance','done'].includes(e.event));
  const step=last?(last.step||(last.event==='done'?'fertig':last.event)):'';
  const pipe=document.getElementById('pipe');
  if(pipe) pipe.innerHTML=['clips','asr','mouth','vsr'].map(s=>`<div class="${s===step?'on':''}">${s}</div>`).join('');
  const log=document.getElementById('log');
  if(log) log.innerHTML=ev.slice().reverse().map(e=>{
    const t=new Date(e.t*1000).toLocaleTimeString();
    const rest=Object.entries(e).filter(([k])=>!['t','event'].includes(k)).map(([k,v])=>`${k}=${typeof v==='string'?v:JSON.stringify(v)}`).join(' ');
    return `<div>${t} <b style="color:#89b4fa">${e.event}</b> ${esc(rest)}</div>`;}).join('')||'<div style="color:#7f849c">keine Ereignisse</div>';
}
async function renderCorpus(){
  const d=await(await fetch(`/api/corpus?limit=30&offset=${COFFSET}&q=${encodeURIComponent(SEARCH)}`)).json();
  const s=d.summary||{};
  document.getElementById('content').innerHTML=`
   <div class="stats">
     <div class="stat"><b>${d.total}</b><span>clips (gefiltert)</span></div>
     <div class="stat"><b>${s.clips_ok??'–'}</b><span>verarbeitet</span></div>
     <div class="stat"><b>${s.hours_ok?fmt(s.hours_ok,2):'–'}</b><span>stunden</span></div>
   </div>
   <div class="grid">${d.items.map(c=>`<div class="card">
      ${c.video?`<video controls preload="metadata" src="/files/${c.video}#t=0.1"></video>`:''}
      <div class="row"><b>${c.clip}</b></div>
      <div class="txt" style="margin-top:4px">${esc(c.text)}</div>
      <div class="meta">${fmt(c.frames/25)} s · ${c.tokens} Tokens</div></div>`).join('')}</div>
   <div style="margin-top:14px;display:flex;gap:10px;align-items:center">
     <button onclick="pageCorpus(-30)">◀ zurück</button>
     <span class="meta">${d.offset+1}–${Math.min(d.offset+d.limit,d.total)} von ${d.total}</span>
     <button onclick="pageCorpus(30)">weiter ▶</button>
   </div>`;
}
function pageCorpus(delta){COFFSET=Math.max(0,COFFSET+delta);renderCorpus();}
async function renderSources(){
  const d=await(await fetch('/api/sources')).json();
  const totalClips=d.reduce((a,b)=>a+b.clips,0);
  document.getElementById('content').innerHTML=`
   <div class="stats">
     <div class="stat"><b>${d.length}</b><span>videos geladen</span></div>
     <div class="stat"><b>${totalClips}</b><span>clips extrahiert</span></div>
     <div class="stat"><b>${fmt(d.reduce((a,b)=>a+(b.duration||0),0),0)}</b><span>minuten material</span></div>
   </div>
   <div class="grid">${d.map(v=>`<div class="card">
      <video controls preload="metadata" src="/files/${v.file}#t=1"></video>
      <div class="row"><b>${v.video}</b></div>
      <div class="meta">${v.duration==null?'?':fmt(v.duration)} min · ${v.size_mb} MB · ${v.clips} Clips</div>
      <div class="meta"><a href="${v.youtube}" target="_blank">Quelle auf YouTube</a></div></div>`).join('')}</div>`;
}
async function renderCatalog(){
  const d=await(await fetch('/api/catalog')).json();
  document.getElementById('content').innerHTML=`
   <div class="stats">
     <div class="stat"><b>${d.total_clips}</b><span>deutsche clips</span></div>
     <div class="stat"><b>${fmt(d.total_hours,0)}</b><span>stunden</span></div>
     <div class="stat"><b>${d.total_videos}</b><span>videos im katalog</span></div>
   </div>
   <p class="meta">MultiVSR (Prajwal et al., ICASSP 2025) – verfügbar ist ${fmt(d.total_hours,0)} h deutsches Material; geladen sind die größten Videos.</p>
   <table><tr><th>Video</th><th>Clips</th><th>Minuten</th><th>Quelle</th></tr>
   ${d.top.map(v=>`<tr><td>${v.video}</td><td>${v.clips}</td><td>${fmt(v.minutes)}</td>
     <td><a href="https://www.youtube.com/watch?v=${v.video}" target="_blank">YouTube</a></td></tr>`).join('')}
   </table>`;
}
setPane(location.hash.replace('#','')==='remote'?'remote':'local');
setInterval(()=>{ if(PANE==='remote') renderRemote();
  else if(VIEW==='sessions'&&CURRENT) loadSession(CURRENT); },4000);
</script></body></html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    print(f"Monitoring: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
