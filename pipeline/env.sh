# In die Shell sourcen:  source pipeline/env.sh
# Alle Caches muessen im Workspace liegen, weil ~/.cache hier read-only ist.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT

export UV_CACHE_DIR="$REPO_ROOT/../.uv-cache"
export UV_TOOL_DIR="$REPO_ROOT/../.uv-tools"
export UV_TOOL_BIN_DIR="$REPO_ROOT/../.uv-tool-bin"

export HF_HOME="$REPO_ROOT/../.hf-cache"
export MPLCONFIGDIR="$REPO_ROOT/../.mplconfig"
export XDG_CACHE_HOME="$REPO_ROOT/../.xdg-cache"

export PYTHONPATH="$REPO_ROOT/pipeline${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$REPO_ROOT/.venv/bin:$PATH"

# GPU optional:  CUDA_DEVICE_ORDER=PCI_BUS_ID
export TOKENIZERS_PARALLELISM=false
