#!/usr/bin/env bash
# Trainingsrechner auf Vast.ai (oder jeder anderen Miet-GPU) einrichten.
#
#   ./scripts/vast_setup.sh
#
# Erwartet: Ubuntu/Debian-Image mit NVIDIA-Treiber (Vast-Images haben das),
# Internetzugang, SSH-Zugang. Danach fehlen nur noch Daten und Modelle --
# die kommen per rsync vom Laptop (scripts/sync_to_gpu.sh).
set -euo pipefail

step() { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }
ok()   { printf '  \033[0;32m✓\033[0m %s\n' "$*"; }
die()  { printf '  \033[0;31m✗\033[0m %s\n' "$*" >&2; exit 1; }

step "GPU prüfen"
command -v nvidia-smi >/dev/null || die "nvidia-smi fehlt – Image ohne Treiber?"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
[ "$VRAM" -ge 20000 ] && ok "${VRAM} MiB – genug, um den Encoder aufzutauen" \
                      || echo "  ! nur ${VRAM} MiB: Batch-Größe entsprechend klein wählen"

step "Systempakete"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git ffmpeg curl rsync >/dev/null
ok "git, ffmpeg, curl, rsync"

step "uv"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
ok "uv $(uv --version)"

step "Repository"
REPO="$HOME/auto_avsr_enhanced"
if [ -d "$REPO/.git" ]; then
  git -C "$REPO" pull -q --ff-only
else
  git clone -q https://github.com/lh01-lft/auto_avsr_enhanced.git "$REPO"
fi
cd "$REPO"
ok "$(git log --oneline -1)"

step "Python-Umgebung"
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-enhance.txt >/dev/null
.venv/bin/python -c "import torch; print(f'  torch {torch.__version__} | CUDA {torch.cuda.is_available()}')"

step "cuBLAS für faster-whisper"
CUBLAS="$REPO/.venv/lib/python3.12/site-packages/nvidia/cublas/lib"
[ -d "$CUBLAS" ] && ok "gefunden: $CUBLAS" || echo "  ! nicht gefunden (nur nötig für Whisper auf GPU)"

step "Fertig"
cat <<EOF

Nächste Schritte (vom Laptop aus):
  ./scripts/sync_to_gpu.sh root@<vast-host> /root/auto_avsr_enhanced

Dann auf der Maschine trainieren, z. B. Encoder auftauen:
  cd $REPO
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=pipeline \\
    .venv/bin/python -m enhance.de_train \\
    --labels data/labels/asr_train.csv --val-labels data/labels/asr_val.csv \\
    --root data/cstm_asr --epochs 30 --lr 3e-4 --batch-max-frames 800 \\
    --grad-accum 2 --unfreeze-encoder-layers 6 --workers 8 \\
    --exp-dir exp/vast_1 --device cuda

Nach dem Lauf: Checkpoints zurückholen
  rsync -av root@<vast-host>:$REPO/exp/vast_1/ ./exp/vast_1/
EOF
