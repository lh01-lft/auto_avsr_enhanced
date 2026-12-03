#!/usr/bin/env bash
# Richtet einen Trainings-Rechner (z. B. RTX 3070) für dieses Projekt ein.
#
#   ./scripts/gpu_setup.sh [/ziel/verzeichnis]
#
# Idempotent: mehrfaches Ausführen ist harmlos. Prüft zuerst die Umgebung,
# installiert dann Python-Umgebung und Abhängigkeiten. Daten und Modelle werden
# separat mit scripts/sync_to_gpu.sh übertragen.
set -euo pipefail

TARGET="${1:-$HOME/auto_avsr_enhanced}"
REPO_URL="https://github.com/lh01-lft/auto_avsr_enhanced.git"

step() { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }
ok()   { printf '  \033[0;32m✓\033[0m %s\n' "$*"; }
warn() { printf '  \033[0;33m!\033[0m %s\n' "$*"; }
die()  { printf '  \033[0;31m✗\033[0m %s\n' "$*" >&2; exit 1; }

step "Umgebung prüfen"

if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/  GPU: /'
  ok "NVIDIA-Treiber vorhanden"
else
  die "nvidia-smi fehlt – ohne NVIDIA-Treiber kein Training"
fi

for tool in git ffmpeg; do
  command -v "$tool" >/dev/null || die "$tool fehlt"
  ok "$tool"
done

if ! command -v uv >/dev/null; then
  warn "uv fehlt – installiere es nach ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
ok "uv $(uv --version)"

DISK_FREE=$(df -BG --output=avail "$(dirname "$TARGET")" 2>/dev/null | tail -1 | tr -dc '0-9')
[ "${DISK_FREE:-0}" -ge 50 ] && ok "${DISK_FREE} GB frei" || warn "nur ${DISK_FREE:-?} GB frei – 50+ GB empfohlen (Daten, Checkpoints)"

CORES=$(nproc)
RAM=$(free -g | awk '/^Mem:/{print $2}')
ok "$CORES Kerne, ${RAM} GB RAM"
[ "${RAM:-0}" -ge 16 ] || warn "unter 16 GB RAM wird das Mund-Cropping zäh"

step "Repository"
if [ -d "$TARGET/.git" ]; then
  git -C "$TARGET" pull --ff-only
  ok "aktualisiert: $TARGET"
else
  git clone "$REPO_URL" "$TARGET"
  ok "geklont nach $TARGET"
fi
cd "$TARGET"

step "Python-Umgebung (3.12)"
if [ ! -x .venv/bin/python ]; then
  uv venv --python 3.12 .venv
fi
ok "$(.venv/bin/python --version)"

step "Abhängigkeiten"
export UV_CACHE_DIR="$TARGET/../.uv-cache"
uv pip install --python .venv/bin/python -r requirements-enhance.txt
ok "Pakete installiert"

step "Kurztest"
.venv/bin/python - <<'PY'
import torch, sys
print(f"  torch {torch.__version__} | CUDA verfügbar: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit("CUDA nicht verfügbar – Treiber/CUDA-Build prüfen")
name = torch.cuda.get_device_name(0)
free, total = torch.cuda.mem_get_info()
print(f"  {name}: {total/1e9:.1f} GB, davon {free/1e9:.1f} GB frei")
PY

step "Fertig"
cat <<EOF

Nächste Schritte:
  1) Auf dem Laptop:   ./scripts/sync_to_gpu.sh <user>@<host>
  2) Auf diesem Rechner trainieren:
       cd $TARGET
       PYTHONPATH=pipeline .venv/bin/python -m enhance.de_train \\
         --labels data/labels/train.csv --val-labels data/labels/val.csv \\
         --root data/cstm --epochs 30 --lr 5e-4 --batch-max-frames 400 \\
         --grad-accum 2 --max-clip-frames 300 --device cuda \\
         --exp-dir exp/gpu_run1
  3) Monitoring:  PYTHONPATH=pipeline .venv/bin/python -m enhance.monitor --port 8765
EOF
