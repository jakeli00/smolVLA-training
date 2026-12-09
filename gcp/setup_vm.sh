#!/bin/bash
# Run once on a fresh GCP Deep Learning VM (Ubuntu 24.04, CUDA 12.9, NVIDIA driver 580).
# Installs ffmpeg, tmux and uv, clones this repo with the LeRobot submodule, and builds the env.
set -euo pipefail

sudo apt-get update -qq
sudo apt-get install -y -qq ffmpeg tmux git build-essential python3.12-dev

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

cd ~
if [ -d smolVLA-training ]; then
  git -C smolVLA-training pull -q && git -C smolVLA-training submodule update --init -q
else
  git clone --recurse-submodules https://github.com/jakeli00/smolVLA-training.git
fi
cd smolVLA-training/lerobot
uv venv --python 3.12 --allow-existing
uv pip install -e ".[core_scripts,training,smolvla]"
cd ..

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
lerobot/.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
echo "Setup done. Next: lerobot/.venv/bin/hf auth login (paste a read token), then bash gcp/train.sh smoke"
