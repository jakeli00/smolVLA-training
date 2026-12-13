"""Plot steering error vs horizon for two runs. Usage: python gcp/plot_compare.py RUN1_METRICS CAMERA_METRICS OUT_PNG"""
import json, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
a = json.load(open(sys.argv[1]))["steer_mae_deg_by_step"]
b = json.load(open(sys.argv[2]))["steer_mae_deg_by_step"]
t = (np.arange(50) + 1) / 30
fig, ax = plt.subplots(figsize=(6, 3.6), dpi=160)
ax.plot(t, a["SmolVLA"], label="SmolVLA, camera + speed", color="#2563eb", lw=2)
ax.plot(t, b["SmolVLA"], label="SmolVLA, camera only", color="#2563eb", lw=2, ls="--")
ax.plot(t, a["hold_last"], label="Repeat last command", color="#d97706", lw=2)
ax.plot(t, a["train_mean"], label="Average", color="#9ca3af", lw=2)
ax.set_xlabel("Time ahead (s)"); ax.set_ylabel("Steering error (deg)")
ax.set_title("Test runs: steering error vs how far ahead it predicts")
ax.grid(alpha=0.3); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(sys.argv[3])
