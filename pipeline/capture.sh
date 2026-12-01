#!/usr/bin/env bash
# Synchronisierte A/V-Aufnahme fuer die Enhance-Pipeline.
#
#   ./pipeline/capture.sh <session_id> [dauer_s] [video_dev] [audio_src]
#
# Beispiel:
#   ./pipeline/capture.sh 2026-12-01_de_01 60 /dev/video0 \
#       alsa_input.usb-GN_Audio_A_S_Jabra_Evolve2_40_SE-00.mono-fallback
#
# Ohne audio_src wird die Standardquelle von PipeWire/PulseAudio genommen.
# Video wird auf 25 fps festgenagelt (LRS3-Konvention) und Audio auf 48 kHz
# aufgenommen; die 16-kHz-Version erzeugt spaeter `enhance ingest`.
set -euo pipefail

SESSION="${1:?Session-ID fehlt}"
DURATION="${2:-60}"
VIDEO_DEV="${3:-/dev/video0}"
AUDIO_SRC="${4:-default}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${AVSR_DATA:-$REPO_ROOT/data}/sessions/$SESSION"

mkdir -p "$OUT_DIR"
echo "Aufnahme -> $OUT_DIR/raw.mkv (${DURATION}s von $VIDEO_DEV, Audio: $AUDIO_SRC)"

ffmpeg -y -hide_banner \
  -f v4l2 -framerate 25 -video_size 1280x720 -i "$VIDEO_DEV" \
  -f pulse -i "$AUDIO_SRC" \
  -t "$DURATION" \
  -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p \
  -c:a aac -b:a 128k -ar 48000 -ac 1 \
  -movflags +faststart \
  "$OUT_DIR/raw.mkv"

cat > "$OUT_DIR/meta.json" <<JSON
{
  "session_id": "$SESSION",
  "recorded_at": "$(date -Iseconds)",
  "duration_s": $DURATION,
  "video_device": "$VIDEO_DEV",
  "audio_source": "$AUDIO_SRC",
  "fps": 25,
  "resolution": "1280x720"
}
JSON

echo "fertig: $OUT_DIR/raw.mkv"
