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
    limit = int(request.args.get("limit", 60))
    offset = int(request.args.get("offset", 0))
    page = rows[offset : offset + limit]
    items = []
    for parts in page:
        vid = REPO_ROOT / parts[0] / parts[1]
        text_path = REPO_ROOT / parts[0] / parts[1].replace("cstm_video_seg24s", "cstm_text_seg24s").replace(".mp4", ".txt")
        items.append(
            {
                "clip": Path(parts[1]).name,
                "video": _rel(vid),
                "text": text_path.read_text(encoding="utf8").strip() if text_path.exists() else "",
                "frames": int(float(parts[2])),
                "tokens": len(parts[3].split()),
            }
        )
    return jsonify({"summary": summary, "total": len(rows), "offset": offset, "items": items})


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
:root{--bg:#1e1e2e;--surface:#313244;--fg:#cdd6f4;--muted:#6c7086;--accent:#89b4fa;--rec:#ff5f5f;--ok:#a6e3a1;}
*{box-sizing:border-box}
body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header{display:flex;gap:16px;align-items:center;padding:14px 20px;border-bottom:1px solid var(--surface);position:sticky;top:0;background:var(--bg);z-index:5}
h1{font-size:16px;margin:0;letter-spacing:.08em;text-transform:uppercase}
.badge{padding:2px 8px;border-radius:999px;background:var(--surface);font-size:12px}
.badge.rec{background:var(--rec);color:#1e1e2e;font-weight:700}
main{display:grid;grid-template-columns:250px 1fr;min-height:calc(100vh - 60px)}
aside{border-right:1px solid var(--surface);padding:12px;overflow:auto;max-height:calc(100vh - 60px)}
.sess{padding:9px 10px;border-radius:6px;cursor:pointer;margin-bottom:4px;background:transparent}
.sess:hover{background:var(--surface)}
.sess.active{background:var(--surface);outline:1px solid var(--accent)}
.sess small{display:block;color:var(--muted);font-size:11px}
section{padding:16px 20px}
.stats{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px}
.stat{background:var(--surface);border-radius:8px;padding:10px 14px;min-width:120px}
.stat b{display:block;font-size:20px}
.stat span{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.06em}
.clip{display:grid;grid-template-columns:280px 1fr;gap:14px;background:var(--surface);border-radius:8px;padding:12px;margin-bottom:12px}
video{width:100%;border-radius:6px;background:#000}
.row{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}
.wer{font-weight:700;padding:1px 8px;border-radius:999px;font-size:12px}
.wer.good{background:var(--ok);color:#1e1e2e}.wer.mid{background:#f9e2af;color:#1e1e2e}.wer.bad{background:var(--rec);color:#1e1e2e}
.txt{margin:4px 0;font-size:13px}
.txt b{display:inline-block;width:38px;color:var(--muted);font-weight:600;font-size:11px}
.meta{color:var(--muted);font-size:11px;font-family:ui-monospace,monospace}
#log{font-family:ui-monospace,monospace;font-size:11px;color:var(--muted);max-height:220px;overflow:auto;background:#11111b;border-radius:8px;padding:10px}
input,button{background:var(--surface);color:var(--fg);border:1px solid #45475a;border-radius:6px;padding:6px 10px;font:inherit}
button{cursor:pointer}button:hover{border-color:var(--accent)}
.pipe{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px}
.pipe div{background:var(--surface);border-radius:999px;padding:4px 12px;font-size:12px;color:var(--muted)}
.pipe div.on{color:#1e1e2e;background:var(--accent);font-weight:700}
</style></head><body>
<header>
  <h1>liprec monitoring</h1>
  <span class="badge" id="state">bereit</span>
  <button onclick="load()">Neu laden</button>
  <button onclick="toggleLog()">Log</button>
  <input id="filter" placeholder="Clips filtern (Text)" oninput="renderClips()" style="margin-left:auto;width:260px">
</header>
<main>
  <aside id="sessions"></aside>
  <section>
    <div class="stats" id="stats"></div>
    <div class="pipe" id="pipe"></div>
    <div id="clips"></div>
    <div id="corpus"></div>
    <h3 style="font-size:13px;color:var(--muted)">Ereignis-Log</h3>
    <div id="log"></div>
  </section>
</main>
<script>
let SESSIONS=[], CURRENT=null, CLIPS=[], showLog=true;
const fmt=(v,d=1)=>v==null?"–":Number(v).toFixed(d);
const werClass=w=>w==null?"":(w<0.15?"good":w<0.4?"mid":"bad");

async function load(){
  SESSIONS = await (await fetch('/api/sessions')).json();
  const box = document.getElementById('sessions');
  box.innerHTML = SESSIONS.map(s=>`<div class="sess ${s.id===CURRENT?'active':''}" onclick="openSession('${s.id}')">
     <div>${s.id}</div><small>${s.n} Clips · ${fmt(s.duration)} s · WER ${s.wer==null?'–':fmt(s.wer*100)+' %'}</small></div>`).join('') || '<small>keine Sessions</small>';
  document.getElementById('state').textContent = SESSIONS.some(s=>s.processing)?'verarbeitet …':'bereit';
  document.getElementById('state').className = 'badge' + (SESSIONS.some(s=>s.processing)?' rec':'');
  if(!CURRENT && SESSIONS.length) openSession(SESSIONS[0].id);
  else if(CURRENT) { await loadSession(CURRENT); }
  loadCorpus();
}
async function openSession(id){
  CURRENT=id; await loadSession(id); await loadLogs(id);
  SESSIONS.forEach(s=>{});
  document.querySelectorAll('.sess').forEach(el=>el.classList.toggle('active', el.textContent.includes(id)));
  load();
}
async function loadSession(id){
  const d = await (await fetch('/api/session/'+id)).json();
  CLIPS = d.clips; window.META = d.meta; window.SUM = d.summary;
  const s = d.summary;
  document.getElementById('stats').innerHTML = [
    ['Clips', s.n],['Dauer', fmt(s.duration)+' s'],['WER', s.wer==null?'–':fmt(s.wer*100)+' %'],
    ['perfekt', s.perfect],['leer', s.failed],['VSR-Rechenzeit', fmt(s.vsr_seconds)+' s'],
  ].map(([k,v])=>`<div class="stat"><b>${v}</b><span>${k}</span></div>`).join('');
  renderClips();
}
function renderClips(){
  const q = (document.getElementById('filter').value||'').toLowerCase();
  const list = CLIPS.filter(c=>!q || JSON.stringify(c).toLowerCase().includes(q));
  document.getElementById('clips').innerHTML = list.map(c=>`
    <div class="clip">
      <div>
        ${c.preview?`<img src="/files/${c.preview}" style="width:100%;border-radius:6px;margin-bottom:8px">`:''}
        ${c.video?`<video controls preload="none" src="/files/${c.video}"></video>`:''}
        <div class="meta">${c.video||''}</div>
      </div>
      <div>
        <div class="row">
          <b>${c.utt_id}</b>
          <span class="wer ${werClass(c.wer)}">WER ${c.wer==null?'–':fmt(c.wer*100,0)+' %'}</span>
          <span class="badge">${fmt(c.duration)} s</span>
          <span class="badge">${c.vsr_seconds!=null?fmt(c.vsr_seconds)+' s VSR':''}</span>
          <span class="badge">${c.ref_source||''}</span>
        </div>
        <div class="txt"><b>REF</b>${c.ref||''}</div>
        <div class="txt"><b>ASR</b>${c.asr||'<i style="color:#6c7086">leer</i>'}</div>
        <div class="txt"><b>VSR</b>${c.hyp||'<i style="color:#6c7086">leer</i>'}</div>
        <div class="meta">Start ${fmt(c.start,2)}s · Ende ${fmt(c.end,2)}s · Frames ${c.vsr_frames||'–'} · Subs ${c.subs??0} Ins ${c.ins??0} Del ${c.dels??0}</div>
      </div>
    </div>`).join('') || '<small>keine Clips</small>';
}
async function loadLogs(id){
  const ev = await (await fetch('/api/logs/'+id)).json();
  const pipe = document.getElementById('pipe');
  const last = [...ev].reverse().find(e=>e.event==='step'||e.event==='utterance'||e.event==='done');
  const step = last? (last.step|| (last.event==='done'?'fertig':last.event)) : '';
  pipe.innerHTML = ['clips','asr','mouth','vsr'].map(s=>`<div class="${s===step?'on':''}">${s}</div>`).join('');
  document.getElementById('log').style.display = showLog?'block':'none';
  document.getElementById('log').innerHTML = ev.slice().reverse().map(e=>{
    const t = new Date(e.t*1000).toLocaleTimeString();
    const rest = Object.entries(e).filter(([k])=>!['t','event'].includes(k)).map(([k,v])=>`${k}=${typeof v==='string'?v:JSON.stringify(v)}`).join(' ');
    return `<div>${t} <b style="color:#89b4fa">${e.event}</b> ${rest}</div>`;
  }).join('') || '<div style="color:#6c7086">noch keine Ereignisse</div>';
}
function toggleLog(){ showLog=!showLog; if(CURRENT) loadLogs(CURRENT); }
async function loadCorpus(){
  const d = await (await fetch('/api/corpus?limit=6')).json();
  if(!d.total){ document.getElementById('corpus').innerHTML=''; return; }
  const s = d.summary||{};
  document.getElementById('corpus').innerHTML = `
    <h3 style="font-size:13px;color:var(--muted)">Trainingskorpus (MultiVSR Deutsch)</h3>
    <div class="stats">
      <div class="stat"><b>${d.total}</b><span>clips gesamt</span></div>
      <div class="stat"><b>${s.hours_ok?fmt(s.hours_ok,2):'–'}</b><span>stunden</span></div>
      <div class="stat"><b>${s.clips_ok??'–'}</b><span>verarbeitet</span></div>
    </div>
    ${d.items.map(c=>`<div class="clip" style="grid-template-columns:200px 1fr">
      <video controls preload="none" src="/files/${c.video}"></video>
      <div><div class="row"><b>${c.clip}</b><span class="badge">${(c.frames/25).toFixed(1)} s</span><span class="badge">${c.tokens} Tokens</span></div>
      <div class="txt">${c.text}</div></div></div>`).join('')}`;
}
load(); setInterval(()=>{ if(CURRENT) loadSession(CURRENT); }, 4000);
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
