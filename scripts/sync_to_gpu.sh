#!/usr/bin/env bash
# Überträgt Daten, Labels und Modelle vom Laptop auf den Trainings-Rechner.
#
#   ./scripts/sync_to_gpu.sh user@host [/pfad/auf/ziel]
#
# Nur was zum Trainieren gebraucht wird: Mund-Clips, Label-Listen, Checkpoints.
# Rohvideos und Sessions bleiben auf dem Laptop.
set -euo pipefail

REMOTE="${1:?Aufruf: $0 user@host [/ziel/pfad]}"
TARGET="${2:-auto_avsr_enhanced}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "Quelle: $REPO_ROOT"
echo "Ziel:   $REMOTE:~/$TARGET"
echo

rsync -av --info=progress2 \
  --exclude '*.pyc' --exclude '__pycache__' \
  "$REPO_ROOT/data/cstm" \
  "$REPO_ROOT/data/labels" \
  "$REPO_ROOT/data/freq" \
  "$REPO_ROOT/models" \
  "$REPO_ROOT/spm" \
  "$REPO_ROOT/recorder/prompts" \
  "$REMOTE:$TARGET/"

echo
echo "Übertragen. Auf dem Zielrechner:"
echo "  cd ~/$TARGET && ./scripts/gpu_setup.sh ."
