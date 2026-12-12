"""Score a trained SmolVLA checkpoint on held-out episodes.

For every frame, the model predicts the next 50 actions (steering rad, speed m/s, ~1.7 s at 30 fps).
Errors are compared with two baselines that never look at the camera:
  train mean  - always predict the train-set mean action
  hold last   - repeat the command sent one frame earlier for all 50 steps
Usage: [CAMERA_ONLY=1] lerobot/.venv/bin/python gcp/eval_test.py CHECKPOINT_DIR [test|val] [STRIDE]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import os

if os.environ.get("CAMERA_ONLY") == "1":  # camera-only checkpoints need the zero-state patch
	sys.path.insert(0, str(Path(__file__).parent))
	import camera_only  # noqa: F401

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

ckpt = Path(sys.argv[1])
split = sys.argv[2] if len(sys.argv) > 2 else "test"
stride = int(sys.argv[3]) if len(sys.argv) > 3 else 1
repo = Path(__file__).resolve().parent.parent
splits = json.load(open(repo / "splits.json"))
episodes = splits["episodes"][split]

torch.manual_seed(0)
policy = SmolVLAPolicy.from_pretrained(ckpt).to("cuda").eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=ckpt)
H = policy.config.chunk_size

meta_fps = 30
ds = LeRobotDataset(
	"ditect-lab/ditect_aoe_lane",
	episodes=episodes,
	delta_timestamps={"action": [i / meta_fps for i in range(-1, H)]},
)
assert ds.fps == meta_fps
stats = json.load(open(ds.root / "meta" / "stats.json"))
train_mean = torch.tensor(stats["action"]["mean"])

idx = list(range(0, len(ds), stride))
loader = DataLoader(torch.utils.data.Subset(ds, idx), batch_size=64, num_workers=6)

err = {"model": [], "train_mean": [], "hold_last": []}
masks = []
saved = {"pred": [], "target": [], "hold": [], "valid": [], "episode": [], "frame": []}
for batch in loader:
	full = batch["action"].float()  # (B, 1+H, 2): index 0 is the previous frame's command
	pad = batch["action_is_pad"]
	target, valid = full[:, 1:], ~pad[:, 1:]
	prev_ok = ~pad[:, 0]
	batch["action"] = full[:, 1:]
	batch["observation.state"] = batch["observation.state"].reshape(len(full), -1)
	batch["action_is_pad"] = pad[:, 1:]
	policy.reset()
	with torch.no_grad():
		pred = post(policy.predict_action_chunk(pre(batch))).float().cpu()[:, :H, :2]
	hold = full[:, :1].expand(-1, H, -1)
	err["model"].append((pred - target).abs())
	for k, v in (("pred", pred), ("target", target), ("hold", hold), ("valid", valid & prev_ok[:, None]),
			("episode", batch["episode_index"]), ("frame", batch["frame_index"])):
		saved[k].append(v.numpy())
	err["train_mean"].append((train_mean - target).abs())
	err["hold_last"].append((hold - target).abs())
	masks.append(valid & prev_ok[:, None])

m = torch.cat(masks).unsqueeze(-1).float()  # (N, H, 1)
out = {"checkpoint": str(ckpt), "split": split, "episodes": episodes, "frames": len(idx), "stride": stride}
for name, e in err.items():
	e = torch.cat(e)
	whole = (e * m).sum((0, 1)) / m.sum((0, 1))
	first = (e[:, 0] * m[:, 0]).sum(0) / m[:, 0].sum(0)
	out[name] = {
		"chunk_mae_steer_rad": round(whole[0].item(), 4),
		"chunk_mae_speed_mps": round(whole[1].item(), 4),
		"step1_mae_steer_rad": round(first[0].item(), 4),
		"step1_mae_speed_mps": round(first[1].item(), 4),
	}
print(json.dumps(out, indent=2))
json.dump(out, open(ckpt.parent.parent / f"eval_{split}_{ckpt.parent.name}.json", "w"), indent=2)
# per-frame predictions, for computing other metrics offline
np.savez_compressed(ckpt.parent.parent / f"pred_{split}_{ckpt.parent.name}.npz",
	train_mean=train_mean.numpy(), **{k: np.concatenate(v) for k, v in saved.items()})
