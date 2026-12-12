#!/bin/bash
# Fine-tune SmolVLA on ditect-lab/ditect_aoe_lane with the run-level split in splits.json.
# Usage (from the repo root): bash gcp/train.sh smoke|full [camera]
# camera: camera-only variant, the speed input is replaced with zeros (gcp/camera_only.py), 16k steps for full.
# smoke: 200 steps to check the GPU pipeline. full: 20k steps, val loss every 1k, checkpoint every 2k.
set -euo pipefail
MODE=${1:-smoke}
VARIANT=${2:-}
FULL_STEPS=20000
[ "$VARIANT" = camera ] && FULL_STEPS=16000
cd "$(dirname "$0")/.."

EPS=$(python3 -c "import json; print(json.dumps(json.load(open('splits.json'))['train_plus_val']).replace(' ', ''))")
STAMP=$(date +%Y%m%d-%H%M)
mkdir -p outputs

if [ "$MODE" = smoke ]; then
  ARGS=(--steps=200 --batch_size=32 --eval_steps=100 --max_eval_samples=512 --save_freq=200 --log_freq=20)
else
  ARGS=(--steps=$FULL_STEPS --batch_size=64 --eval_steps=1000 --save_freq=2000 --log_freq=100)
fi

TRAIN=(lerobot/.venv/bin/lerobot-train)
NAME="$MODE"
if [ "$VARIANT" = camera ]; then
  TRAIN=(lerobot/.venv/bin/python gcp/train_camera_only.py)
  NAME="camera_${MODE}"
fi

"${TRAIN[@]}" \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=ditect-lab/ditect_aoe_lane \
  --dataset.episodes="$EPS" \
  --dataset.eval_split=0.117 \
  --rename_map='{"observation.images.front": "observation.images.camera1"}' \
  --num_workers=6 \
  --output_dir="outputs/${NAME}_${STAMP}" \
  --job_name="smolvla_lane_${NAME}" \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --trackio.enable=true \
  "${ARGS[@]}" 2>&1 | tee "outputs/${NAME}_${STAMP}.log"
