//! liprec – Aufnahme-Fenster für den Lippenlese-Korpus.
//!
//! Ein Fenster, eine Aufgabe: den Satz anzeigen, der gesprochen werden soll,
//! und sichtbar machen, ob wirklich aufgenommen wird. Kamera und Mikrofon
//! laufen über ffmpeg-Unterprozesse; die Aufnahme ist derselbe Aufruf wie in
//! `pipeline/capture.sh`, damit die Clips kompatibel bleiben.
//!
//! Aufnahmeformat ist 1080p bei 30 fps: bei 720p ist die Mundbreite (~49 px)
//! kleiner als das Eingangsfenster des VSR-Modells (88x88), das Modell müsste
//! also Details hochrechnen. Kodiert wird mit NVENC, falls vorhanden.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui;

const PREVIEW_W: usize = 640;
const PREVIEW_H: usize = 480;
const CAPTURE_SIZE: &str = "1920x1080";

// --------------------------------------------------------------------------- //
// Farben aus dem Omarchy-Theme
// --------------------------------------------------------------------------- //

#[derive(Clone, Copy)]
struct Palette {
    accent: egui::Color32,
    background: egui::Color32,
    surface: egui::Color32,
    foreground: egui::Color32,
    muted: egui::Color32,
    rec: egui::Color32,
}

impl Default for Palette {
    fn default() -> Self {
        Self {
            accent: egui::Color32::from_rgb(0x89, 0xb4, 0xfa),
            background: egui::Color32::from_rgb(0x1e, 0x1e, 0x2e),
            surface: egui::Color32::from_rgb(0x31, 0x32, 0x44),
            foreground: egui::Color32::from_rgb(0xcd, 0xd6, 0xf4),
            muted: egui::Color32::from_rgb(0x6c, 0x70, 0x86),
            rec: egui::Color32::from_rgb(0xff, 0x5f, 0x5f),
        }
    }
}

fn hex_color(text: &str) -> Option<egui::Color32> {
    let hex = text.trim().trim_matches('"').strip_prefix('#')?;
    if hex.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some(egui::Color32::from_rgb(r, g, b))
}

fn load_palette() -> Palette {
    let mut p = Palette::default();
    let path = std::env::var("OMARCHY_THEME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join(".local/state/omarchy/current/theme/colors.toml")
        });
    let Ok(text) = std::fs::read_to_string(path) else {
        return p;
    };
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let Some(color) = hex_color(value) else { continue };
        match key.trim() {
            "accent" => p.accent = color,
            "background" => p.background = color,
            "foreground" => p.foreground = color,
            "muted" => p.muted = color,
            "selection" | "dark_background" => p.surface = color,
            _ => {}
        }
    }
    p
}

// --------------------------------------------------------------------------- //
// Umgebung
// --------------------------------------------------------------------------- //

fn repo_root() -> PathBuf {
    std::env::var("AVSR_REPO")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/home/lo/tmp/auto_avsr_enhanced"))
}

fn video_device() -> String {
    std::env::var("LIPREC_DEVICE").unwrap_or_else(|_| "/dev/video0".to_string())
}

fn audio_source() -> String {
    std::env::var("LIPREC_AUDIO").unwrap_or_else(|_| "default".to_string())
}

fn prompts_path() -> PathBuf {
    if let Ok(p) = std::env::var("LIPREC_PROMPTS") {
        return PathBuf::from(p);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for candidate in [
                dir.join("prompts_de.txt"),
                dir.join("../../../prompts_de.txt"), // target/release -> recorder/
            ] {
                if candidate.exists() {
                    return candidate;
                }
            }
        }
    }
    repo_root().join("recorder/prompts_de.txt")
}

fn load_prompts() -> Vec<String> {
    std::fs::read_to_string(prompts_path())
        .map(|text| {
            text.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty() && !l.starts_with('#'))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', " ")
}

fn unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn session_id_now() -> String {
    format!("session-{}", unix_secs())
}

/// NVENC einmal beim Start testen: die RTX 4060 kodiert 1080p ohne CPU-Last,
/// libx264 bleibt der Fallback auf Maschinen ohne NVIDIA-Karte.
fn nvenc_available() -> bool {
    Command::new("ffmpeg")
        .args([
            "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
            "nullsrc=s=320x240:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

// --------------------------------------------------------------------------- //
// Kamera-Vorschau über ffmpeg
// --------------------------------------------------------------------------- //

struct Preview {
    child: Child,
    stop: Arc<AtomicBool>,
    frame: Arc<Mutex<Option<egui::ColorImage>>>,
}

impl Preview {
    fn start() -> std::io::Result<Self> {
        let mut child = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "v4l2",
                "-input_format",
                "mjpeg",
                "-framerate",
                "30",
                "-video_size",
                "640x480",
                "-i",
                &video_device(),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .stdin(Stdio::null())
            .spawn()?;

        let mut stdout = child.stdout.take().expect("stdout");
        let stop = Arc::new(AtomicBool::new(false));
        let frame = Arc::new(Mutex::new(None));
        let frame_thread = Arc::clone(&frame);
        let stop_thread = Arc::clone(&stop);
        let size = PREVIEW_W * PREVIEW_H * 3;

        std::thread::spawn(move || {
            let mut buf = vec![0u8; size];
            while !stop_thread.load(Ordering::Relaxed) {
                if stdout.read_exact(&mut buf).is_err() {
                    break;
                }
                *frame_thread.lock().unwrap() =
                    Some(egui::ColorImage::from_rgb([PREVIEW_W, PREVIEW_H], &buf));
            }
        });

        Ok(Self {
            child,
            stop,
            frame,
        })
    }

    fn take_frame(&self) -> Option<egui::ColorImage> {
        self.frame.lock().unwrap().take()
    }
}

impl Drop for Preview {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// --------------------------------------------------------------------------- //
// Mikrofonpegel über ffmpeg
// --------------------------------------------------------------------------- //

struct LevelMeter {
    child: Child,
    stop: Arc<AtomicBool>,
    value: Arc<Mutex<f32>>,
}

impl LevelMeter {
    fn start() -> std::io::Result<Self> {
        let mut child = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "pulse",
                "-i",
                &audio_source(),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "s16le",
                "-",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .stdin(Stdio::null())
            .spawn()?;

        let mut stdout = child.stdout.take().expect("stdout");
        let stop = Arc::new(AtomicBool::new(false));
        let value = Arc::new(Mutex::new(0.0f32));
        let value_thread = Arc::clone(&value);
        let stop_thread = Arc::clone(&stop);

        std::thread::spawn(move || {
            let mut buf = vec![0u8; 6400]; // 200 ms bei 16 kHz mono i16
            while !stop_thread.load(Ordering::Relaxed) {
                if stdout.read_exact(&mut buf).is_err() {
                    break;
                }
                let mut sum = 0.0f64;
                let mut n = 0usize;
                for chunk in buf.chunks_exact(2) {
                    let s = i16::from_le_bytes([chunk[0], chunk[1]]) as f64 / 32768.0;
                    sum += s * s;
                    n += 1;
                }
                let rms = (sum / n.max(1) as f64).sqrt();
                let db = 20.0 * rms.max(1e-6).log10();
                let level = ((db + 60.0) / 60.0).clamp(0.0, 1.0) as f32;
                let mut guard = value_thread.lock().unwrap();
                *guard = 0.6 * *guard + 0.4 * level;
            }
        });

        Ok(Self {
            child,
            stop,
            value,
        })
    }

    fn level(&self) -> f32 {
        *self.value.lock().unwrap()
    }
}

impl Drop for LevelMeter {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}


// --------------------------------------------------------------------------- //
// Verarbeitungs-Ansicht: liest die Ereignisse, die die Python-Pipeline schreibt
// --------------------------------------------------------------------------- //

const STEPS: [(&str, &str); 4] = [
    ("clips", "Clips schneiden (ffmpeg)"),
    ("asr", "Transkription (faster-whisper large-v3)"),
    ("mouth", "Mund erkennen (MediaPipe)"),
    ("vsr", "Lippenlesen (auto_avsr)"),
];

struct Viewer {
    progress_path: PathBuf,
    offset: u64,
    current_step: String,
    i: usize,
    n: usize,
    preview_path: Option<PathBuf>,
    texture: Option<(PathBuf, egui::TextureHandle)>,
    ref_text: String,
    asr_text: String,
    hyp_text: String,
    wer: Option<f64>,
    done: bool,
}

impl Viewer {
    fn new(progress_path: PathBuf) -> Self {
        Self {
            progress_path,
            offset: 0,
            current_step: String::new(),
            i: 0,
            n: 0,
            preview_path: None,
            texture: None,
            ref_text: String::new(),
            asr_text: String::new(),
            hyp_text: String::new(),
            wer: None,
            done: false,
        }
    }

    /// Neue Zeilen aus der JSONL-Datei lesen (nur der zugewachsene Teil).
    fn poll(&mut self, ctx: &egui::Context) {
        use std::io::{Read, Seek, SeekFrom};
        if let Ok(mut f) = std::fs::File::open(&self.progress_path) {
            if f.seek(SeekFrom::Start(self.offset)).is_ok() {
                let mut buf = String::new();
                if f.read_to_string(&mut buf).is_ok() {
                    self.offset += buf.len() as u64;
                    for line in buf.lines() {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                            self.apply(&v);
                        }
                    }
                }
            }
        }
        if let Some(path) = self.preview_path.clone() {
            let stale = match &self.texture {
                Some((p, _)) => p != &path,
                None => true,
            };
            if stale {
                if let Ok(img) = image::open(&path) {
                    let rgba = img.to_rgba8();
                    let size = [rgba.width() as usize, rgba.height() as usize];
                    let color = egui::ColorImage::from_rgba_unmultiplied(size, &rgba.into_raw());
                    let tex = ctx.load_texture(path.to_string_lossy(), color, egui::TextureOptions::LINEAR);
                    self.texture = Some((path, tex));
                }
            }
        }
    }

    fn apply(&mut self, v: &serde_json::Value) {
        let text = |key: &str| v.get(key).and_then(|x| x.as_str()).map(str::to_string);
        match v.get("event").and_then(|e| e.as_str()).unwrap_or("") {
            "step" => {
                if let Some(step) = text("step") {
                    self.current_step = step;
                }
                if let Some(i) = v.get("i").and_then(|x| x.as_u64()) {
                    self.i = i as usize;
                }
                if let Some(n) = v.get("n").and_then(|x| x.as_u64()) {
                    self.n = n as usize;
                }
                if let Some(t) = text("text") {
                    self.asr_text = t;
                }
            }
            "mouth" => {
                self.current_step = "mouth".into();
                if let Some(p) = text("preview") {
                    self.preview_path = Some(PathBuf::from(p));
                }
                if let Some(t) = text("text") {
                    self.hyp_text = t;
                }
            }
            "utterance" => {
                self.current_step = "vsr".into();
                if let Some(i) = v.get("i").and_then(|x| x.as_u64()) {
                    self.i = i as usize;
                }
                if let Some(n) = v.get("n").and_then(|x| x.as_u64()) {
                    self.n = n as usize;
                }
                if let Some(r) = text("ref") {
                    self.ref_text = r;
                }
                if let Some(a) = text("asr") {
                    self.asr_text = a;
                }
                if let Some(h) = text("hyp") {
                    self.hyp_text = h;
                }
            }
            "done" => {
                self.done = true;
                if let Some(w) = v.get("wer").and_then(|x| x.as_f64()) {
                    self.wer = Some(w);
                }
            }
            _ => {}
        }
    }

    fn step_index(step: &str) -> usize {
        STEPS.iter().position(|(id, _)| *id == step).unwrap_or(0)
    }

    fn ui(&mut self, ui: &mut egui::Ui, palette: Palette) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("VERARBEITUNG").size(11.0).color(palette.muted));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some(wer) = self.wer {
                    ui.label(egui::RichText::new(format!("WER {:.1} %", wer * 100.0))
                        .size(16.0).color(palette.accent));
                }
            });
        });
        ui.add_space(6.0);

        let active = Self::step_index(&self.current_step);
        for (idx, (_, label)) in STEPS.iter().enumerate() {
            let (marker, color) = if self.done || idx < active {
                ("✓", palette.accent)
            } else if idx == active {
                ("▶", palette.rec)
            } else {
                ("·", palette.muted)
            };
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(marker).size(14.0).color(color));
                ui.label(egui::RichText::new(*label).size(13.0).color(if idx == active {
                    palette.foreground
                } else {
                    palette.muted
                }));
            });
        }

        ui.add_space(6.0);
        let frac = if self.n > 0 { self.i as f32 / self.n as f32 } else { 0.0 };
        ui.add(egui::ProgressBar::new(frac).text(format!("{} / {}", self.i, self.n)));

        ui.add_space(8.0);
        let available = ui.available_size();
        if let Some((_, tex)) = &self.texture {
            let size = tex.size_vec2();
            let scale = (available.x / size.x).min((available.y - 70.0).max(60.0) / size.y);
            ui.add(egui::Image::new((tex.id(), size * scale)));
        } else {
            ui.label(egui::RichText::new("warte auf das erste Vorschaubild ...")
                .size(13.0).color(palette.muted));
        }

        ui.add_space(6.0);
        for (tag, value, color) in [
            ("REF", &self.ref_text, palette.foreground),
            ("ASR", &self.asr_text, palette.muted),
            ("VSR", &self.hyp_text, palette.accent),
        ] {
            if !value.is_empty() {
                ui.label(egui::RichText::new(format!("{tag}: {value}")).size(12.0).color(color));
            }
        }
    }
}

// --------------------------------------------------------------------------- //
// Aufnahme
// --------------------------------------------------------------------------- //

struct Recording {
    child: Child,
    started: Instant,
    dir: PathBuf,
    session: String,
    prompt: String,
    prompt_index: usize,
    encoder: String,
    markers_path: PathBuf,
    marker_count: usize,
}

impl Recording {
    fn start(session: String, prompt: String, prompt_index: usize) -> std::io::Result<Self> {
        let nvenc = nvenc_available();
        let encoder = if nvenc { "h264_nvenc" } else { "libx264" };

        let dir = repo_root().join("data/sessions").join(&session);
        std::fs::create_dir_all(dir.join("utt"))?;
        let out = dir.join("raw.mkv");

        let mut args: Vec<String> = vec![
            "-y".into(),
            "-hide_banner".into(),
            "-loglevel".into(),
            "error".into(),
            "-f".into(),
            "v4l2".into(),
            "-input_format".into(),
            "mjpeg".into(),
            "-framerate".into(),
            "30".into(),
            "-video_size".into(),
            CAPTURE_SIZE.into(),
            "-i".into(),
            video_device(),
            "-f".into(),
            "pulse".into(),
            "-i".into(),
            audio_source(),
            "-t".into(),
            "900".into(),
            "-c:v".into(),
            encoder.into(),
        ];
        if nvenc {
            args.extend([
                "-preset".into(),
                "p5".into(),
                "-rc".into(),
                "vbr".into(),
                "-cq".into(),
                "19".into(),
            ]);
        } else {
            args.extend([
                "-preset".into(),
                "veryfast".into(),
                "-crf".into(),
                "18".into(),
            ]);
        }
        args.extend([
            "-pix_fmt".into(),
            "yuv420p".into(),
            "-c:a".into(),
            "aac".into(),
            "-b:a".into(),
            "128k".into(),
            "-ar".into(),
            "48000".into(),
            "-ac".into(),
            "1".into(),
            "-movflags".into(),
            "+faststart".into(),
            out.to_str().unwrap().into(),
        ]);

        let mut child = Command::new("ffmpeg")
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()?;

        if let Some(err) = child.stderr.take() {
            std::thread::spawn(move || {
                let reader = BufReader::new(err);
                for line in reader.lines().map_while(Result::ok) {
                    eprintln!("ffmpeg: {line}");
                }
            });
        }

        let markers_path = dir.join("markers.jsonl");
        let _ = std::fs::write(&markers_path, b"");

        Ok(Self {
            child,
            started: Instant::now(),
            dir,
            session,
            prompt,
            prompt_index,
            encoder: encoder.to_string(),
            markers_path,
            marker_count: 0,
        })
    }

    fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// Satzgrenze setzen: die Zeitmarke schliesst den gerade gesprochenen Satz
    /// ab. Sofort auf Platte, damit auch ein Absturz die Marker behaelt.
    fn add_marker(&mut self, prompt_index: usize, text: &str) -> f64 {
        let t = self.started.elapsed().as_secs_f64();
        let line = format!(
            "{{\"t\": {t:.3}, \"prompt_index\": {prompt_index}, \"prompt_text\": \"{}\"}}\n",
            json_escape(text)
        );
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.markers_path)
        {
            let _ = f.write_all(line.as_bytes());
        }
        self.marker_count += 1;
        t
    }

    fn stop(mut self) -> Option<(PathBuf, u64, String)> {
        if let Some(stdin) = self.child.stdin.as_mut() {
            let _ = stdin.write_all(b"q\n");
            let _ = stdin.flush();
        }
        let status = self.child.wait().ok()?;
        let raw = self.dir.join("raw.mkv");
        let size = std::fs::metadata(&raw).map(|m| m.len()).unwrap_or(0);
        if size < 1024 {
            eprintln!("Aufnahme fehlgeschlagen: {status:?}");
            return None;
        }
        let seconds = self.started.elapsed().as_secs();
        let meta = format!(
            "{{\n  \"session_id\": \"{}\",\n  \"recorded_at_unix\": {},\n  \"duration_s\": {},\n  \"video_device\": \"{}\",\n  \"audio_source\": \"{}\",\n  \"capture_fps\": 30,\n  \"resolution\": \"{}\",\n  \"encoder\": \"{}\",\n  \"recorder\": \"liprec-rs\",\n  \"prompt_index\": {},\n  \"prompt_text\": \"{}\"\n}}\n",
            json_escape(&self.session),
            unix_secs(),
            seconds,
            json_escape(&video_device()),
            json_escape(&audio_source()),
            CAPTURE_SIZE,
            self.encoder,
            self.prompt_index,
            json_escape(&self.prompt)
        );
        let _ = std::fs::write(self.dir.join("meta.json"), meta);
        Some((raw, seconds, self.session.clone()))
    }
}

// --------------------------------------------------------------------------- //
// App
// --------------------------------------------------------------------------- //

enum Mode {
    Idle,
    Recording,
    Processing,
}

struct App {
    palette: Palette,
    mode: Mode,
    preview: Option<Preview>,
    meter: Option<LevelMeter>,
    texture: Option<egui::TextureHandle>,
    recording: Option<Recording>,
    prompts: Vec<String>,
    prompt_index: usize,
    status: String,
    session_info: String,
    last_session: Option<String>,
    process_status: Arc<Mutex<String>>,
    process_done: Arc<AtomicBool>,
    camera_ok: bool,
    anim_start: Instant,
    viewer: Option<Viewer>,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_pixels_per_point(1.15);
        let mut app = Self {
            palette: load_palette(),
            mode: Mode::Idle,
            preview: None,
            meter: None,
            texture: None,
            recording: None,
            prompts: load_prompts(),
            prompt_index: 0,
            status: "Bereit – Space startet die Aufnahme".into(),
            session_info: String::new(),
            last_session: None,
            process_status: Arc::new(Mutex::new(String::new())),
            process_done: Arc::new(AtomicBool::new(true)),
            camera_ok: false,
            anim_start: Instant::now(),
            viewer: None,
        };
        app.start_idle_devices();

        // Demo-/Skript-Modus: Session vorwaehlen und optional direkt verarbeiten
        if let Ok(session) = std::env::var("LIPREC_SESSION") {
            if !session.is_empty() {
                app.last_session = Some(session.clone());
                app.session_info = session.clone();
                let progress = repo_root()
                    .join("data/sessions")
                    .join(&session)
                    .join("progress.jsonl");
                app.viewer = Some(Viewer::new(progress));
                if std::env::var("LIPREC_PROCESS").is_ok() {
                    app.process_last();
                }
            }
        }
        app
    }

    fn start_idle_devices(&mut self) {
        if self.preview.is_none() {
            match Preview::start() {
                Ok(p) => {
                    self.preview = Some(p);
                    self.camera_ok = true;
                }
                Err(e) => {
                    self.camera_ok = false;
                    self.status = format!("Kamera nicht verfügbar: {e}");
                }
            }
        }
        if self.meter.is_none() {
            self.meter = LevelMeter::start().ok();
        }
    }

    fn stop_idle_devices(&mut self) {
        self.preview = None;
        self.texture = None;
    }

    fn current_prompt(&self) -> &str {
        if self.prompts.is_empty() {
            "Frei sprechen – der Text wird später transkribiert."
        } else {
            self.prompts[self.prompt_index % self.prompts.len()].as_str()
        }
    }

    fn start_recording(&mut self) {
        self.stop_idle_devices(); // Kamera an ffmpeg abgeben
        let session = session_id_now();
        let prompt = self.current_prompt().to_string();
        match Recording::start(session, prompt, self.prompt_index) {
            Ok(rec) => {
                self.recording = Some(rec);
                self.mode = Mode::Recording;
                self.status = "AUFNAHME LÄUFT – N = Satz fertig, Space = beenden".into();
            }
            Err(e) => {
                self.status = format!("Aufnahme nicht gestartet: {e}");
                self.start_idle_devices();
            }
        }
    }

    /// Schliesst den laufenden Satz ab und zeigt den naechsten Prompt.
    fn mark_and_advance(&mut self) {
        let prompt = self.current_prompt().to_string();
        let idx = self.prompt_index;
        let mut count = 0;
        if let Some(rec) = self.recording.as_mut() {
            rec.add_marker(idx, &prompt);
            count = rec.marker_count;
        }
        if !self.prompts.is_empty() {
            self.prompt_index = (idx + 1) % self.prompts.len();
        }
        self.status = format!("AUFNAHME LÄUFT – {count} Sätze markiert · Space beendet");
    }

    fn stop_recording(&mut self) {
        // Letzten Satz abschliessen, damit er eine Endmarke hat.
        let prompt = self.current_prompt().to_string();
        let idx = self.prompt_index;
        if let Some(rec) = self.recording.as_mut() {
            rec.add_marker(idx, &prompt);
        }
        if let Some(rec) = self.recording.take() {
            match rec.stop() {
                Some((_path, seconds, session)) => {
                    self.session_info = format!("{session} · {seconds} s");
                    self.last_session = Some(session);
                    self.status = "Gespeichert – P verarbeitet, N nächster Satz".into();
                    if !self.prompts.is_empty() {
                        self.prompt_index = (self.prompt_index + 1) % self.prompts.len();
                    }
                }
                None => self.status = "Aufnahme fehlgeschlagen – Kamera belegt?".into(),
            }
        }
        self.mode = Mode::Idle;
        self.start_idle_devices();
    }

    fn process_last(&mut self) {
        let Some(session) = self.last_session.clone() else {
            self.status = "Noch keine Aufnahme vorhanden".into();
            return;
        };
        self.mode = Mode::Processing;
        self.status = "Verarbeite: Clips → Transkription → Mund-ROI → VSR → WER".into();
        self.process_done.store(false, Ordering::Relaxed);

        let session_dir = repo_root().join("data/sessions").join(&session);
        let progress_path = session_dir.join("progress.jsonl");
        let preview_dir = session_dir.join("preview");
        let _ = std::fs::remove_file(&progress_path);
        self.viewer = Some(Viewer::new(progress_path.clone()));
        let status = Arc::clone(&self.process_status);
        let done = Arc::clone(&self.process_done);
        let repo = repo_root();
        let progress_arg = progress_path.to_string_lossy().to_string();
        let preview_arg = preview_dir.to_string_lossy().to_string();
        std::thread::spawn(move || {
            let output = Command::new(repo.join(".venv/bin/python"))
                .current_dir(&repo)
                .env("PYTHONPATH", repo.join("pipeline"))
                .env("HF_HOME", "/home/lo/tmp/.hf-cache")
                .env("MPLCONFIGDIR", "/home/lo/tmp/.mplconfig")
                .args({
                    let mut a = vec![
                        "-m".to_string(), "enhance.cli".to_string(), "all".to_string(),
                        "--session".to_string(), session.clone(),
                        "--lang".to_string(), "de".to_string(),
                        "--model".to_string(), "large-v3".to_string(),
                        "--ckpt".to_string(), "models/vsr_trlrs3vox2_base.pth".to_string(),
                        "--progress".to_string(), progress_arg.clone(),
                        "--preview-dir".to_string(), preview_arg.clone(),
                    ];
                    // Auf Wunsch CPU erzwingen (z. B. wenn parallel trainiert wird)
                    if let Ok(device) = std::env::var("LIPREC_CLI_DEVICE") {
                        a.push("--device".to_string());
                        a.push(device);
                    }
                    a
                })
                .output();
            let text = match output {
                Ok(out) if out.status.success() => {
                    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
                    let last = stdout
                        .lines()
                        .rev()
                        .find(|l| !l.trim().is_empty())
                        .unwrap_or("fertig")
                        .trim()
                        .to_string();
                    format!("fertig: {last}")
                }
                Ok(out) => {
                    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
                    let last = stderr
                        .lines()
                        .rev()
                        .find(|l| !l.trim().is_empty())
                        .unwrap_or("unbekannter Fehler")
                        .trim()
                        .to_string();
                    format!("Fehler: {last}")
                }
                Err(e) => format!("Start fehlgeschlagen: {e}"),
            };
            *status.lock().unwrap() = text;
            done.store(true, Ordering::Relaxed);
        });
    }

    fn ui_top(&mut self, ui: &mut egui::Ui) {
        egui::Frame::none()
            .fill(self.palette.surface)
            .rounding(egui::Rounding::same(6.0))
            .inner_margin(egui::Margin::same(14.0))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("SATZ ZUM SPRECHEN")
                            .size(11.0)
                            .color(self.palette.muted),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let counter = if self.prompts.is_empty() {
                            "–".to_string()
                        } else {
                            format!(
                                "{} / {}",
                                self.prompt_index % self.prompts.len() + 1,
                                self.prompts.len()
                            )
                        };
                        ui.label(
                            egui::RichText::new(counter)
                                .size(12.0)
                                .color(self.palette.muted),
                        );
                    });
                });
                ui.add_space(6.0);
                let prompt = self.current_prompt().to_string();
                ui.label(
                    egui::RichText::new(prompt)
                        .size(26.0)
                        .color(self.palette.foreground),
                );
            });
    }

    fn ui_center(&mut self, ui: &mut egui::Ui) {
        if matches!(self.mode, Mode::Processing) {
            if let Some(viewer) = self.viewer.as_mut() {
                viewer.poll(ui.ctx());
                let palette = self.palette;
                viewer.ui(ui, palette);
                return;
            }
        }
        let size = ui.available_size();
        let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
        let painter = ui.painter_at(rect);

        painter.rect_filled(
            rect,
            egui::Rounding::same(6.0),
            egui::Color32::from_rgb(10, 10, 16),
        );

        if matches!(self.mode, Mode::Recording) {
            painter.rect_stroke(
                rect,
                egui::Rounding::same(6.0),
                egui::Stroke::new(3.0, self.palette.rec),
            );

            let phase = (self.anim_start.elapsed().as_millis() % 1100) as f32 / 1100.0;
            let alpha = (0.35 + 0.65 * (1.0 - (phase - 0.5).abs() * 2.0)).clamp(0.0, 1.0);
            let dot = egui::Color32::from_rgba_unmultiplied(
                self.palette.rec.r(),
                self.palette.rec.g(),
                self.palette.rec.b(),
                (alpha * 255.0) as u8,
            );
            let center = rect.center();
            painter.circle_filled(center + egui::vec2(0.0, -110.0), 13.0, dot);
            painter.text(
                center + egui::vec2(0.0, -60.0),
                egui::Align2::CENTER_CENTER,
                "REC",
                egui::FontId::proportional(30.0),
                self.palette.rec,
            );

            let secs = self
                .recording
                .as_ref()
                .map(|r| r.elapsed().as_secs())
                .unwrap_or(0);
            painter.text(
                center + egui::vec2(0.0, 20.0),
                egui::Align2::CENTER_CENTER,
                format!("{:02}:{:02}", secs / 60, secs % 60),
                egui::FontId::monospace(92.0),
                self.palette.foreground,
            );
            painter.text(
                center + egui::vec2(0.0, 100.0),
                egui::Align2::CENTER_CENTER,
                "Satz oben sprechen · N = Satz fertig · Space = Aufnahme beenden",
                egui::FontId::proportional(15.0),
                self.palette.muted,
            );
        } else {
            if let Some(frame) = self.preview.as_ref().and_then(|p| p.take_frame()) {
                if let Some(texture) = &mut self.texture {
                    texture.set(frame, egui::TextureOptions::LINEAR);
                } else {
                    self.texture = Some(ui.ctx().load_texture(
                        "camera",
                        frame,
                        egui::TextureOptions::LINEAR,
                    ));
                }
            }
            if let Some(texture) = &self.texture {
                let image_size = texture.size_vec2();
                let scale = (rect.width() / image_size.x).min(rect.height() / image_size.y);
                let draw = egui::Rect::from_center_size(rect.center(), image_size * scale);
                painter.image(
                    texture.id(),
                    draw,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
            } else if !self.camera_ok {
                let status = self.status.clone();
                painter.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    status,
                    egui::FontId::proportional(15.0),
                    self.palette.muted,
                );
            }
        }
    }

    fn ui_bottom(&mut self, ui: &mut egui::Ui) {
        let level = self.meter.as_ref().map(|m| m.level()).unwrap_or(0.0);
        let (rect, _) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), 16.0),
            egui::Sense::hover(),
        );
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, egui::Rounding::same(8.0), self.palette.surface);
        if level > 0.02 {
            let fill =
                egui::Rect::from_min_size(rect.min, egui::vec2(rect.width() * level, rect.height()));
            painter.rect_filled(fill, egui::Rounding::same(8.0), self.palette.accent);
        } else {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "kein Signal – Mikrofon prüfen",
                egui::FontId::proportional(10.0),
                self.palette.muted,
            );
        }

        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(&self.status)
                    .size(13.0)
                    .color(self.palette.foreground),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(&self.session_info)
                        .size(12.0)
                        .color(self.palette.muted),
                );
            });
        });
        ui.label(
            egui::RichText::new(
                "Space Aufnahme starten/beenden · N Satz fertig + nächster · B zurück · P verarbeiten · Q beenden   |   1080p30 · Gesicht ~50% der Bildhöhe",
            )
            .size(11.0)
            .color(self.palette.muted),
        );
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        ctx.request_repaint_after(Duration::from_millis(80));

        if !self.process_done.load(Ordering::Relaxed) {
            self.status = self.process_status.lock().unwrap().clone();
            if self.process_done.load(Ordering::Relaxed) && matches!(self.mode, Mode::Processing) {
                self.mode = Mode::Idle;
            }
        }

        let (space, next, prev, proc_key, quit) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::Space),
                i.key_pressed(egui::Key::N),
                i.key_pressed(egui::Key::B),
                i.key_pressed(egui::Key::P),
                i.key_pressed(egui::Key::Q),
            )
        });
        match self.mode {
            Mode::Recording => {
                if space {
                    self.stop_recording();
                } else if next {
                    self.mark_and_advance();
                }
            }
            Mode::Idle => {
                if space {
                    self.start_recording();
                } else if next && !self.prompts.is_empty() {
                    self.prompt_index = (self.prompt_index + 1) % self.prompts.len();
                } else if prev && !self.prompts.is_empty() {
                    self.prompt_index =
                        (self.prompt_index + self.prompts.len() - 1) % self.prompts.len();
                } else if proc_key {
                    self.process_last();
                }
            }
            Mode::Processing => {}
        }
        if quit {
            // Nicht mitten in der Aufnahme beenden: erst sauber abschliessen.
            if matches!(self.mode, Mode::Recording) {
                self.stop_recording();
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }

        let mut visual = egui::Visuals::dark();
        visual.panel_fill = self.palette.background;
        visual.window_fill = self.palette.background;
        visual.override_text_color = Some(self.palette.foreground);
        ctx.set_visuals(visual);

        let frame = egui::Frame::none()
            .fill(self.palette.background)
            .inner_margin(egui::Margin::same(14.0));

        egui::TopBottomPanel::top("prompt")
            .frame(frame)
            .show(ctx, |ui| self.ui_top(ui));

        egui::TopBottomPanel::bottom("status")
            .frame(frame)
            .show(ctx, |ui| self.ui_bottom(ui));

        egui::CentralPanel::default()
            .frame(
                egui::Frame::none()
                    .fill(self.palette.background)
                    .inner_margin(egui::Margin::same(14.0)),
            )
            .show(ctx, |ui| self.ui_center(ui));
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([900.0, 700.0])
            .with_min_inner_size([640.0, 520.0])
            .with_app_id("liprec")
            .with_title("liprec – Aufnahme"),
        ..Default::default()
    };
    eframe::run_native(
        "liprec",
        options,
        Box::new(|cc| Ok(Box::new(App::new(cc)))),
    )
}
