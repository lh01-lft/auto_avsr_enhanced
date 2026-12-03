#!/usr/bin/env bash
# Synchronisierte A/V-Aufnahme fuer die Enhance-Pipeline.
#
#   ./pipeline/capture.sh <session_id> [dauer_s] [video_dev] [audio_src] [fps] [groesse]
#
# Beispiel:
#   ./pipeline/capture.sh 2026-12-01_de_01 60 /dev/video0 "" 30 1280x720
#
# Ohne audio_src wird die Standardquelle von PipeWire/PulseAudio genommen.
# Aufgenommen wird mit der nativen Kamera-Framerate (meist 30); auf die fuer
# LRS3 ueblichen 25 fps wird erst beim Schneiden (enhance ingest) normiert.
# Mehrere Kamera-Setups werden durchprobiert (MJPEG zuerst, dann Rohformat,
# dann kleinere Aufloesung), weil Webcams sehr unterschiedliche Modi melden.
set -euo pipefail

SESSION="${1:?Session-ID fehlt}"
DURATION="${2:-60}"
VIDEO_DEV="${3:-/dev/video0}"
AUDIO_SRC="${4:-default}"
FPS="${5:-30}"
SIZE="${6:-1280x720}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${AVSR_DATA:-$REPO_ROOT/data}/sessions/$SESSION"
OUT="$OUT_DIR/raw.mkv"

mkdir -p "$OUT_DIR"
echo "Aufnahme -> $OUT  (${DURATION}s, $VIDEO_DEV @ ${FPS}fps ${SIZE}, Audio: $AUDIO_SRC)"

capture() {
  local size="$1"; shift
  ffmpeg -y -hide_banner -loglevel error \
    -f v4l2 "$@" -framerate "$FPS" -video_size "$size" -i "$VIDEO_DEV" \
    -f pulse -i "$AUDIO_SRC" \
    -t "$DURATION" \
    -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p \
    -c:a aac -b:a 128k -ar 48000 -ac 1 \
    -movflags +faststart \
    "$OUT"
}

ok=0
for attempt in "-input_format mjpeg|$SIZE" "|$SIZE" "-input_format mjpeg|640x480" "|640x480"; do
  extra="${attempt%%|*}"; size="${attempt##*|}"
  echo "  Versuch: ${extra:-roh} $size"
  # shellcheck disable=SC2086
  if capture "$size" $extra; then ok=1; break; fi
done

if [ "$ok" -ne 1 ]; then
  echo "FEHLER: keine Aufnahme moeglich (Kamera belegt oder Rechte?)" >&2
  exit 1
fi

cat > "$OUT_DIR/meta.json" <<JSON
{
  "session_id": "$SESSION",
  "recorded_at": "$(date -Iseconds)",
  "duration_s": $DURATION,
  "video_device": "$VIDEO_DEV",
  "audio_source": "$AUDIO_SRC",
  "capture_fps": $FPS,
  "requested_size": "$SIZE"
}
JSON

echo "fertig: $OUT ($(du -h "$OUT" | cut -f1))"
