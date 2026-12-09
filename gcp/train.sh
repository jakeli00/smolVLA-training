#!/bin/bash
# Fine-tune SmolVLA on ditect-lab/ditect_aoe_lane with the run-level split in splits.json.
# Usage (from the repo root): bash gcp/train.sh smoke|full
# smoke: 200 steps to check the GPU pipeline. full: 20k steps, val loss every 1k, checkpoint every 2k.
set -euo pipefail
MODE=${1:-smoke}
cd "$(dirname "$0")/.."

EPS=$(python3 -c "import json; print(json.dumps(json.load(open('splits.json'))['train_plus_val']).replace(' ', ''))")
STAMP=$(date +%Y%m%d-%H%M)
mkdir -p outputs

if [ "$MODE" = smoke ]; then
  ARGS=(--steps=200 --batch_size=32 --eval_steps=100 --max_eval_samples=512 --save_freq=200 --log_freq=20)
else
  ARGS=(--steps=20000 --batch_size=64 --eval_steps=1000 --save_freq=2000 --log_freq=100)
fi

lerobot/.venv/bin/lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=ditect-lab/ditect_aoe_lane \
  --dataset.episodes="$EPS" \
  --dataset.eval_split=0.117 \
  --rename_map='{"observation.images.front": "observation.images.camera1"}' \
  --num_workers=6 \
  --output_dir="outputs/${MODE}_${STAMP}" \
  --job_name="smolvla_lane_${MODE}" \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --trackio.enable=true \
  "${ARGS[@]}" 2>&1 | tee "outputs/${MODE}_${STAMP}.log"
