"""Accuracy-style metrics from the per-frame predictions saved by eval_test.py.

Usage: python gcp/report_metrics.py PRED_NPZ [OUT_DIR] [MODEL_LABEL]
Writes metrics.json and error_vs_horizon.png to OUT_DIR (default: next to the npz).
"""
import json
import sys
from pathlib import Path

import numpy as np

npz = Path(sys.argv[1])
out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else npz.parent
out_dir.mkdir(parents=True, exist_ok=True)
model_label = sys.argv[3] if len(sys.argv) > 3 else "SmolVLA"
d = np.load(npz)
pred, target, hold, valid = d["pred"], d["target"], d["hold"], d["valid"]
mean = np.broadcast_to(d["train_mean"], target.shape)
episode = d["episode"]
splits = json.load(open(Path(__file__).resolve().parent.parent / "splits.json"))
ep_to_run = {e: run for run, eps in splits["run_to_episodes"].items() for e in eps}

DEG = 180 / np.pi
STEER, SPEED = 0, 1
predictors = {"SmolVLA": pred, "hold_last": hold, "train_mean": mean}


def stats(p, j, mask):
	"""Error stats for action dim j over the (frame, step) entries selected by mask."""
	e = (p[..., j] - target[..., j])[mask]
	t = target[..., j][mask]
	r = {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e**2).mean())),
		"r2": float(1 - (e**2).sum() / ((t - t.mean()) ** 2).sum())}
	if j == STEER:
		r |= {"mae_deg": r["mae"] * DEG,
			"within_2deg": float((np.abs(e) < 2 / DEG).mean()),
			"within_5deg": float((np.abs(e) < 5 / DEG).mean())}
	else:
		r |= {"within_0.05mps": float((np.abs(e) < 0.05).mean()),
			"within_0.10mps": float((np.abs(e) < 0.10).mean())}
	return r


H = target.shape[1]
first = np.zeros_like(valid)
first[:, 0] = valid[:, 0]
last = np.zeros_like(valid)
last[:, -1] = valid[:, -1]
turn = valid & (np.abs(target[..., STEER]) > 0.1)  # > 5.7 deg
straight = valid & (np.abs(target[..., STEER]) < 0.02)
windows = {"chunk_all_50": valid, "step_1": first, "step_50": last, "chunk_turns": turn, "chunk_straight": straight}

m = {"frames": int(len(pred)), "horizon_steps": H, "fps": 30,
	"turn_share": float(turn.sum() / valid.sum()), "straight_share": float(straight.sum() / valid.sum())}
for name, p in predictors.items():
	m[name] = {w: {"steer": stats(p, STEER, mask), "speed": stats(p, SPEED, mask)} for w, mask in windows.items()}

# turn direction: does the predicted steering have the right sign when the car is clearly turning
for name, p in predictors.items():
	m[name]["turn_direction_acc"] = float((np.sign(p[..., STEER][turn]) == np.sign(target[..., STEER][turn])).mean())

# per test run, steering chunk MAE
m["per_run_steer_mae_deg"] = {}
for e in np.unique(episode):
	run = ep_to_run[int(e)]
	sel = valid & (episode == e)[:, None]
	for name, p in predictors.items():
		m["per_run_steer_mae_deg"].setdefault(run, {}).setdefault(name, [])
		m["per_run_steer_mae_deg"][run][name].append((np.abs(p[..., STEER] - target[..., STEER])[sel]).tolist())
for run, v in m["per_run_steer_mae_deg"].items():
	for name in v:
		v[name] = float(np.mean(np.concatenate(v[name])) * DEG)

# error vs how far ahead
curve = {name: [float(np.abs(p[:, k, STEER] - target[:, k, STEER])[valid[:, k]].mean() * DEG) for k in range(H)]
	for name, p in predictors.items()}
m["steer_mae_deg_by_step"] = curve
json.dump(m, open(out_dir / "metrics.json", "w"), indent=2)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

t = (np.arange(H) + 1) / 30
fig, ax = plt.subplots(figsize=(6, 3.6), dpi=160)
for name, label, c in (("SmolVLA", model_label, "#2563eb"),
		("hold_last", "Repeat last command", "#d97706"), ("train_mean", "Train-set mean", "#9ca3af")):
	ax.plot(t, curve[name], label=label, color=c, lw=2)
ax.set_xlabel("Time ahead (s)")
ax.set_ylabel("Steering MAE (deg)")
ax.set_title("Test runs: steering error vs prediction horizon")
ax.grid(alpha=0.3)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(out_dir / "error_vs_horizon.png")
print(json.dumps({k: m[k] for k in ("frames", "turn_share", "straight_share")}, indent=1))
