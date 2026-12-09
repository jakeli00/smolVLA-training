import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd


# Recompute meta/stats.json from the train split only, so val and test runs
# don't leak into normalization. Usage: python compute_train_stats.py data/lerobot/aoe_lane
root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/lerobot/aoe_lane")
splits = json.load(open(Path(__file__).parent / "splits.json"))
train = set(splits["episodes"]["train"])

frames = pd.concat(pd.read_parquet(f) for f in sorted((root / "data").glob("*/*.parquet")))
frames = frames[frames["episode_index"].isin(train)]

stats_file = root / "meta" / "stats.json"
stats = json.load(open(stats_file))
for key in stats:
	# SmolVLA does not normalize images, so image stats are left as written by LeRobot
	if key.startswith("observation.images"):
		continue
	x = np.stack(frames[key].to_numpy()).astype(np.float64)
	if x.ndim == 1:
		x = x[:, None]
	stats[key] = {
		"min": x.min(0).tolist(),
		"max": x.max(0).tolist(),
		"mean": x.mean(0).tolist(),
		"std": x.std(0).tolist(),
		"count": [len(x)],
		**{f"q{q:02d}": np.quantile(x, q / 100, axis=0).tolist() for q in (1, 10, 50, 90, 99)},
	}

json.dump(stats, open(stats_file, "w"), indent=4)
print(f"Wrote {stats_file} from {len(train)} train episodes, {len(frames)} frames")
