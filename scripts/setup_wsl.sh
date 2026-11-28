#!/usr/bin/env bash
# Python + MineStudio setup inside WSL2 Ubuntu 22.04. Run as your normal user; safe to rerun.
#
# System packages (need your sudo password; run once by hand):
#   sudo apt update && sudo apt install -y openjdk-8-jdk xvfb mesa-utils libegl1-mesa \
#       libgl1-mesa-dev libglu1-mesa-dev build-essential ffmpeg
# Phase 1 below (Python packages, weights) doesn't need them, so it can run while apt does.
# Ubuntu 22.04, not 24.04: 24.04 has no libegl1-mesa (MineStudio issue #21).
# apt's JDK 8, not conda's: conda's Java hung the simulator (issue #12).
set -euo pipefail

VENV="${VENV:-$HOME/.venvs/steve-monitor}"
MINESTUDIO_REF="${MINESTUDIO_REF:-278aa85}"   # master as of 2025-10-10; PLAN.md decision D2
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MINESTUDIO_DIR="${MINESTUDIO_DIR:-$HOME/.minestudio}"   # engine outside /tmp, which WSL can wipe

# --- Phase 1: Python environment and weights (no sudo) ---
# uv builds the venv without python3-venv and resolves MineStudio's large dependency set quickly.
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

[ -x "$VENV/bin/python" ] || uv venv --python /usr/bin/python3.10 "$VENV"
grep -q MINESTUDIO_DIR "$VENV/bin/activate" || echo "export MINESTUDIO_DIR=\"$MINESTUDIO_DIR\"" >> "$VENV/bin/activate"
source "$VENV/bin/activate"

# PyTorch first from the CUDA 12.4 index, so MineStudio's torch>=2.3.1 is already satisfied.
uv pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

# MineStudio pins opencv 4.8.0.74, which PyPI yanked (issue #25), so uv refuses it; override the pin.
# transformers<5: STEVE-1 tokenizes its prompt with transformers' CLIP tokenizer, so stay on the 4.x
# line MineStudio was written against rather than let a new major version change the text embedding.
OVERRIDES="$(mktemp)"
printf '%s\n' 'opencv-python==4.10.0.84' 'opencv-python-headless==4.10.0.84' 'numpy<2' 'transformers>=4.40,<5' > "$OVERRIDES"
uv pip install "minestudio @ git+https://github.com/CraftJarvis/MineStudio.git@${MINESTUDIO_REF}" --override "$OVERRIDES"

# psutil is used by MineStudio but not declared (issue #21). The rest is for the monitors.
uv pip install psutil xgboost scikit-learn pandas pyarrow pyyaml matplotlib pytest --override "$OVERRIDES"
# Put src/ on the path with a .pth file instead of `pip install -e`: an editable build has to write
# src/*.egg-info on /mnt/c, which fails when the Windows side created that folder first.
SITE="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "$REPO_DIR/src" > "$SITE/steve_monitor_src.pth"

# STEVE-1 weights (MineCLIP is bundled inside) and the CLIP tokenizer it loads by name.
python - <<'EOF'
from huggingface_hub import snapshot_download
path = snapshot_download("CraftJarvis/MineStudio_STEVE-1.official")
snapshot_download("openai/clip-vit-base-patch16", allow_patterns=["*.json", "*.txt"])
print("STEVE-1 weights revision (record in PLAN.md D2):", path.rstrip("/").rsplit("/", 1)[-1])
EOF

# --- Phase 2: simulator check (needs the apt packages) ---
if ! java -version 2>&1 | grep -q '"1\.8' || ! command -v xvfb-run >/dev/null; then
  echo "Phase 1 done. Install the apt packages listed at the top of this script, then rerun it." >&2
  exit 2
fi
# Downloads the 458 MB engine (HF CraftJarvis/SimulatorEngine) and runs a short headless rollout.
python -m minestudio.simulator.entry -y
echo "MineStudio simulator OK. Activate later with: source $VENV/bin/activate"
