# smolVLA-training

Post-training [SmolVLA](https://huggingface.co/lerobot/smolvla_base) into a **lane-following policy** for the DitecT Lab scaled autonomous car (E1).

The pipeline takes the car's raw driving recordings (ROS 2 bags + front camera video), converts them into a [LeRobot](https://github.com/huggingface/lerobot) dataset, and fine-tunes SmolVLA (450M) to map camera frames to steering and speed. The trained policy is meant to run on the car's Jetson.

## Quick start (training)

The converted dataset is already on Hugging Face, so you can go straight to training. You don't need the raw data or `convert_runs.py`.

1. **Get access.** Send Jake your GitHub and Hugging Face usernames, then accept both invites:
   - GitHub: this repo (`jakeli00/smolVLA-training`)
   - Hugging Face: the [`ditect-lab`](https://huggingface.co/ditect-lab) org, which holds the private datasets
2. **Make a Hugging Face token** with read access at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
3. **Clone, install, and log in:**
   ```bash
   git clone --recurse-submodules https://github.com/jakeli00/smolVLA-training.git
   cd smolVLA-training/lerobot
   uv venv --python 3.12
   uv pip install -e ".[core_scripts,training,smolvla]"
   cd ..
   lerobot/.venv/bin/hf auth login      # paste your token
   ```
4. **Train.** Run the command under [Fine-tune SmolVLA](#2-fine-tune-smolvla). It downloads [`ditect-lab/ditect_aoe_lane`](https://huggingface.co/datasets/ditect-lab/ditect_aoe_lane) (2.8 GB) automatically on the first run.

To check that you can reach the dataset before training:
```bash
lerobot/.venv/bin/python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; d=LeRobotDataset('ditect-lab/ditect_aoe_lane'); print(d.meta.total_episodes, 'episodes,', d.meta.total_frames, 'frames')"
```
It should print `102 episodes, 148371 frames`.

## Status

| Step | Status |
|---|---|
| Convert raw runs to a LeRobot dataset | Done: 102 episodes, 148,371 frames (~82 min) from the AoE 2026 runs |
| Fine-tune SmolVLA on the dataset | Done: 20,000-step GCP L4 run, final checkpoint scored on the test runs (see Changelog) |
| Camera-only variant (no speed input) | Done: 16,000-step GCP L4 run; steers almost as well from the camera alone (2.4° vs 2.3°, see Changelog) |
| Closed-loop evaluation on the track | Planned |
| Export for the Jetson (TensorRT) | Planned |

## Results in plain terms

**Short version:** the trained model has learned to steer the car by looking at the road. It is not yet better than a simple rule at choosing speed. All numbers come from 4 recorded runs the model never saw during training. It has not driven the car yet.

**What the model does.** It looks at one camera frame plus the car's current speed, and predicts what the driver will do for the next 1.7 seconds (50 steering and speed commands).

**How we scored it.** We compared its predictions with what the human driver actually did, on runs 11, 22, 27 and 34, and averaged the errors. To check that the camera adds something, we compared it with two simple rules that never look at the camera:
- *Average:* always predict the average steering and speed from the training runs.
- *Repeat last command:* assume the driver keeps doing exactly what they did a moment ago.

| | Steering error over the next 1.7 s | Steering error, very next command | Speed error over the next 1.7 s |
|---|---|---|---|
| **Trained SmolVLA** | **2.3°** | 1.1° | 0.041 m/s |
| Repeat last command | 3.0° | 0.1° | 0.023 m/s |
| Average | 7.1° | 7.1° | 0.098 m/s |

**What this means**
- **Steering works.** Looking 1.7 s ahead, the model's steering is 24% more accurate than repeating the last command and 3 times more accurate than the average. Repeating the last command can't see a turn coming; the model can, because it reads the road in the image.
- **For the very next command, "repeat last command" wins.** Steering barely changes from one frame to the next, and the model is deliberately not shown the previous command (it learned to copy it instead of using the camera when we gave it that).
- **Speed isn't learned yet.** The driver mostly holds one speed per run, so copying the last speed beats the model.
- **More training won't help much.** Going from 12,000 to 20,000 training steps improved steering by under 2%. Better results will need more or different data, or changes to the model setup.
- **Not measured yet:** how it drives on the real track, where its own small errors can build up, and how fast it runs on the Jetson. SmolVLA before fine-tuning was also not scored. It was built to output robot-arm joint angles, so its output for this car is not meaningful.

**Does it need the speed input? No, it steers from the camera.** A second run hid the speed from the model completely, so it saw only the camera frame. On the same test runs:

| | Steering error over 1.7 s | Predictions within 2° | Predictions within 5° | Error on turns | Right turn direction on curves |
|---|---|---|---|---|---|
| With speed (first run) | 2.3° | 64% | 89% | 2.5° | 97% |
| **Camera only** | **2.4°** | 62% | 89% | 2.5° | 97% |
| Repeat last command | 3.0° | 56% | 79% | 3.0° | 94% |

On turns the two models are equally accurate, so the steering comes from reading the road in the image. Knowing its speed helps a little only for the very next command and on straights. As expected, the camera-only model is worse at speed (0.067 vs 0.041 m/s), because one frame doesn't show how fast the car is going.

![Steering error vs how far ahead it predicts](docs/steering_error_vs_horizon.png)

Both models start worse than "repeat last command" for the very next command, but pass it at about 0.55 s ahead. By 1.7 s ahead their error is about half.

**Data use.** Every recorded run was used, split by whole run so no run appears in two sets: 77% of frames to train the model, 11% (validation) to pick the best checkpoint, and 12% (test) only for the final score above. Details are in [Data splits](#data-splits) and the [Changelog](#changelog).

## Repository structure

```
.
├── convert_runs.py        # raw ROS 2 runs -> LeRobot dataset
├── splits.json            # train / val / test split, by run
├── compute_train_stats.py # rewrites meta/stats.json from the train split only
├── conversion_guide.pdf   # write-up of the conversion (labeling sections are outdated)
├── gcp/                   # make_vm.sh, setup_vm.sh, train.sh (smoke|full [camera]),
│                          # camera_only.py + train_camera_only.py (camera-only variant),
│                          # eval_test.py (offline scoring), report_metrics.py (accuracy breakdown),
│                          # plot_compare.py (two-run chart)
├── docs/                  # charts used in this README
├── lerobot/               # LeRobot, as a git submodule pinned to the version we use
└── data/                  # not in git, download from Hugging Face (see "Data")
    ├── raw/               # one folder per run (E1-1022-01 ... E1-1022-40)
    └── lerobot/aoe_lane/  # converted dataset written by convert_runs.py
```

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- ffmpeg (for video encoding and decoding)
- A Hugging Face account with access to the `ditect-lab` org (see [Data](#data))
- A CUDA GPU for training. Apple Silicon (MPS) works for testing but is slow.
- About 10 GB of free disk to rebuild the dataset (4.3 GB raw + 2.8 GB output + temporary frames)

### Tested environment

The dataset on the Hub was built with exactly this setup:

| | Version |
|---|---|
| Machine | MacBook, Apple A18 Pro, macOS 26.6 |
| Python | 3.12.15 (uv 0.12) |
| LeRobot | 0.6.2, submodule commit `3f797de` |
| PyTorch | 2.11.0 |
| rosbags | 0.11.9 |
| PyAV | 15.1.0 |
| OpenCV | 4.13.0 (`opencv-python-headless`, installed by LeRobot) |
| pandas / numpy | 2.3.3 / 2.2.6 |
| huggingface_hub | 1.33.0 |
| ffmpeg | 9.0.2 (Homebrew) |

## Setup

```bash
# 1. Clone with the LeRobot submodule (pinned to the commit above)
git clone --recurse-submodules https://github.com/jakeli00/smolVLA-training.git
cd smolVLA-training

# 2. Create the environment inside lerobot/ and install LeRobot with SmolVLA
cd lerobot
uv venv --python 3.12
uv pip install -e ".[core_scripts,training,smolvla]"
uv pip install rosbags          # ROS 2 bag reader, only needed for convert_runs.py
cd ..

# 3. Log in to Hugging Face (needed to download the private datasets)
lerobot/.venv/bin/hf auth login
```

- If you already cloned without `--recurse-submodules`, run `git submodule update --init`.
- On macOS, install ffmpeg with `brew install ffmpeg`.
- Every command in this README runs from the repo root and uses the venv's Python directly (`lerobot/.venv/bin/...`), so you never need to activate it.

## Data

The data is too large for git, so it lives in two **private** dataset repos in the [ditect-lab](https://huggingface.co/ditect-lab) Hugging Face org:

| Repo | Size | Contents | Needed for |
|---|---|---|---|
| [`ditect-lab/ditect_aoe_lane`](https://huggingface.co/datasets/ditect-lab/ditect_aoe_lane) | 2.8 GB | converted LeRobot dataset | training |
| [`ditect-lab/ditect_aoe_raw`](https://huggingface.co/datasets/ditect-lab/ditect_aoe_raw) | 4.3 GB | raw runs (video + ROS 2 bags) | re-running `convert_runs.py` |

### Getting access

1. Create a free account at [huggingface.co](https://huggingface.co/join) and send your username to Jake. He'll add you to the `ditect-lab` org.
2. Accept the invite at [huggingface.co/ditect-lab](https://huggingface.co/ditect-lab).
3. Create an access token (read access is enough) at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) and log in on your machine:

```bash
lerobot/.venv/bin/hf auth login
```

### Downloading

For training you don't need to download anything by hand. `lerobot-train --dataset.repo_id=ditect-lab/ditect_aoe_lane` fetches the dataset automatically and caches it in `~/.cache/huggingface/lerobot/`.

To get local copies instead:

```bash
# Converted dataset -> data/lerobot/aoe_lane
lerobot/.venv/bin/hf download ditect-lab/ditect_aoe_lane --repo-type dataset --local-dir data/lerobot/aoe_lane

# Raw runs -> data/raw (only needed to re-run the conversion)
lerobot/.venv/bin/hf download ditect-lab/ditect_aoe_raw --repo-type dataset --local-dir data/raw
```

### Raw run format

```
data/raw/E1-1022-01/
├── video.ts      # front camera, 1280x960 @ 30 fps, mounted upside down
├── frames.csv    # wall-clock time of each video frame
├── meta.json     # car id, start/end time, steering trim, topics
└── bag/          # ROS 2 bag (.db3): /ackermann_cmd and /odom at ~50 Hz
```

Runs 08 and 16 have empty bags and run 12 has no video frames. The script skips all three automatically.

## Usage

### 1. Rebuild the dataset from the raw runs

Skip this if you only want to train, since the converted dataset is already on the Hub. These steps reproduce `ditect-lab/ditect_aoe_lane` from scratch.

**a. Download the raw runs** (4.3 GB) into `data/raw`:

```bash
lerobot/.venv/bin/hf download ditect-lab/ditect_aoe_raw --repo-type dataset --local-dir data/raw
```

You should end up with 40 folders, `data/raw/E1-1022-01` through `data/raw/E1-1022-40`.

**b. Point the script at your copy.** The two paths at the top of `convert_runs.py` are absolute paths on Jake's machine. Change them to your repo location:

```python
raw = Path("/path/to/smolVLA-training/data/raw")
out = Path("/path/to/smolVLA-training/data/lerobot/aoe_lane")
```

**c. Run the conversion:**

```bash
lerobot/.venv/bin/python -u convert_runs.py | tee data/convert_log.txt
```

This takes about 2 hours on the machine above, almost all of it AV1 video encoding. It prints one line per run, for example `E1-1022-01: 4 episodes, 4321 of 5270 frames kept`, and finishes with:

```
Done: 102 episodes, 148371 frames in .../data/lerobot/aoe_lane
```

The script refuses to run if `out` already exists, so delete that folder before rebuilding.

**d. Check the result:**

```bash
lerobot/.venv/bin/python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; \
d=LeRobotDataset('ditect-lab/ditect_aoe_lane', root='data/lerobot/aoe_lane'); \
print(d.meta.total_episodes, d.meta.total_frames); s=d[0]; print(s['task'], s['observation.images.front'].shape, s['action'])"
```

This should print `102 148371`, then `follow the lane torch.Size([3, 480, 640])` and a 2-value action.

What the script does for each run:

1. Matches every video frame to the steering/speed command at or just after it, and to the latest odometry reading. The largest gaps are about 20 ms for commands and 25 ms for odometry.
2. Splits the run into episodes, where each episode is a stretch with commanded speed above 0.05 m/s. Stops under 1 s stay inside an episode, and stretches under 2 s are dropped.
3. Rotates each frame 180 degrees, resizes it to 640x480 and writes it with:

| Feature | Shape | Contents |
|---|---|---|
| `observation.images.front` | 480x640x3 | front camera |
| `observation.state` | 1 | measured speed (m/s) from `/odom` |
| `action` | 2 | steering (rad), speed (m/s) |
| `task` | text | `"follow the lane"` (same for every frame) |

The episode rules are the constants at the top of the script (`MIN_SPEED`, `MAX_GAP_S`, `MIN_EPISODE_S`). Changing them gives a different episode count.

The state is measured speed only. An earlier version also included the previous steering command, but steering is unchanged from the previous frame 43% of the time (mostly on straights), so copying it scored 0.002 rad test error without looking at the camera. Dropping it forces the policy to steer from the image.

**e. Recompute the normalization stats from the train split only**, so val and test runs don't leak into normalization:

```bash
lerobot/.venv/bin/python compute_train_stats.py data/lerobot/aoe_lane
```

**f. (Optional) Publish a rebuilt dataset to the org.** This replaces the files on the Hub, so check with Jake first:

```bash
lerobot/.venv/bin/python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; \
LeRobotDataset('ditect-lab/ditect_aoe_lane', root='data/lerobot/aoe_lane').push_to_hub(private=True, license=None)"
```

### Data splits

`splits.json` splits the 102 episodes **by run**, so no run appears in two splits (episodes from the same run share lighting and track position). Val and test runs were picked so each split has the same mix of speeds and steering as the whole dataset:

| Split | Runs | Episodes | % frames | stopped / slow / medium / fast | mean speed | % hard left |
|---|---|---|---|---|---|---|
| Train | 29 runs | 79 | 77.0 | 1.5 / 23.4 / 50.2 / 24.8 % | 0.342 m/s | 1.0 |
| Val | 06, 14, 30, 32 | 11 | 11.4 | 1.0 / 25.4 / 50.5 / 23.1 % | 0.339 m/s | 1.2 |
| Test | 11, 22, 27, 34 | 12 | 11.7 | 1.1 / 22.6 / 51.5 / 24.8 % | 0.343 m/s | 1.9 |

Speed bins are commanded speed: slow 0.05-0.25, medium 0.25-0.45, fast at least 0.45 m/s. Training gets `train_plus_val` (train episodes, then val). LeRobot's `--dataset.eval_split=0.117` holds out the last 11, which are exactly the val episodes, and reports their loss every `--eval_steps`. Test episodes are never passed to training and are scored once at the end.

Test baselines to beat (no camera): predicting the train mean gives 0.117 rad steering and 0.145 m/s speed error; copying the steering from 1 s earlier gives 0.062 rad.

### 2. Fine-tune SmolVLA

This is a starting command based on the [LeRobot SmolVLA guide](https://huggingface.co/docs/lerobot/smolvla). Tune the batch size and steps for your GPU.

```bash
EPS=$(python3 -c "import json; print(json.dumps(json.load(open('splits.json'))['train_plus_val']).replace(' ', ''))")
lerobot/.venv/bin/lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=ditect-lab/ditect_aoe_lane \
  --dataset.episodes="$EPS" \
  --dataset.eval_split=0.117 \
  --eval_steps=1000 \
  --rename_map='{"observation.images.front": "observation.images.camera1"}' \
  --batch_size=64 \
  --steps=20000 \
  --save_freq=2000 \
  --output_dir=outputs/train/smolvla_lane \
  --job_name=smolvla_lane \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --trackio.enable=true
```

`--rename_map` maps our camera name onto the camera slot SmolVLA was pretrained with. To train from a local copy, add `--dataset.root=data/lerobot/aoe_lane`. Run `trackio show` to watch the training curves locally.

## Changelog

A running log of changes to the data and training runs, newest first. Hugging Face dataset commits are on [`ditect-lab/ditect_aoe_lane`](https://huggingface.co/datasets/ditect-lab/ditect_aoe_lane/commits/main); the `v3.0` tag always points at the current version.

### 2026-12-12: Camera-only run

**Question.** The first model steered better than "repeat last command" (2.3° vs 3.0° over 1.7 s), but it saw the camera frame *and* the car's measured speed. This run asks how well it steers from the camera alone.

**The one change.** The speed input is replaced with zeros during training and scoring (`gcp/camera_only.py`), so the model gets no speed information and has to steer from the image. SmolVLA always expects a state input, so we zero it rather than remove it. The dataset is unchanged. Everything else matches the first run: same train/val/test split, train-only normalization stats, batch 64, same learning-rate schedule. The only other difference is 16,000 steps instead of 20,000, since the first run had levelled off by then. The vision encoder stays frozen, as in the first run, so any difference comes from removing speed alone.

**How to run it.**
```bash
bash gcp/train.sh smoke camera   # 200-step check
bash gcp/train.sh full camera    # 16,000 steps
CAMERA_ONLY=1 lerobot/.venv/bin/python gcp/eval_test.py outputs/camera_full_<stamp>/checkpoints/<step>/pretrained_model val 20
```
A camera-only checkpoint must always be run with the patch (`CAMERA_ONLY=1`, or `import camera_only` on the car). Otherwise the model receives a real speed it never saw in training.

**Compute.** New Spot L4 VM (`g2-standard-8`) in us-west1-a, created with `gcp/make_vm.sh`, since the us-east zones were out of capacity. Same setup as before.

**Smoke test** (`camera_smoke_20261212-2026`, 200 steps, batch 32): training loss 0.85 → 0.49, val loss 0.370 (step 100) / 0.387 (step 200), checkpoint saved, log confirms the speed input is zeroed. That is a little higher than the first run's smoke test (0.32), as expected with less input; 200 steps is too short to judge.

**Plan for scoring.** Pick the checkpoint by validation steering error, as before. Score it once on the test runs (11, 22, 27, 34). Report the same table as the first run, plus % of predictions within 2° and 5°, error on turns vs straights, and how often the predicted turn direction is right on curves.

**What the result will tell us**

| Camera-only steering error over 1.7 s | Meaning |
|---|---|
| About 2.3° (same as the first run) | Steering comes from the camera; the speed input wasn't doing the work. This is the expected result. |
| Worse, but still under 3.0° | The camera does most of the work, but knowing its own speed helps the model time turns. |
| 3.0° or worse | The camera alone isn't enough with a frozen vision encoder. The next step would be unfreezing it. |

Speed error will likely get worse, since a single frame doesn't show how fast the car is moving. That isn't what this run is testing.

| Run | Setup | Status |
|---|---|---|
| `camera_full_20261212-2030` | L4, batch 64, 16,000 steps, val every 1k, checkpoint every 2k, ~1.11 s/step (~5 h 50 min) | Done, no preemption |

**Result: steering comes from the camera.** The camera-only model's steering error over 1.7 s is 2.37° against 2.28° for the first run (4% worse), which falls in the first row of the table above. On turns the two are the same (2.48° vs 2.47°) and both get the turn direction right on 97% of curves. The small gap comes from the very next command (1.29° vs 1.13°) and straights (1.99° vs 1.86°), where knowing the speed helps a little. Speed error rose from 0.041 to 0.067 m/s, now worse than repeating the last speed (0.023 m/s), as predicted.

**Validation (picks the checkpoint).** Every 20th frame of the 4 validation runs, steering error over the 50-step chunk:

| Step | 2k | 4k | 6k | **8k** | 10k | 12k | 14k | 16k |
|---|---|---|---|---|---|---|---|---|
| Steering (rad) | 0.0411 | 0.0407 | 0.0376 | **0.0352** | 0.0358 | 0.0360 | 0.0355 | 0.0355 |

Step 8,000 was picked. Steps 10k-16k are within 2% of it, so the model levels off after about 8k. The first run's best was 0.0342. As in the first run, the flow-matching val loss rose after step 3k (0.351 to 0.710) while the steering error kept improving, so val loss is again a poor guide to checkpoint choice.

**Test (scored once, every frame, 17,343 frames).** The first run's step-20,000 checkpoint was re-scored with the same script for the new metrics. It was not re-selected, and its main numbers matched its earlier test score exactly.

| Steering | With speed (run 1, 20k) | Camera only (8k) | Repeat last command | Average |
|---|---|---|---|---|
| Error over 1.7 s | 2.28° | 2.37° | 3.01° | 7.07° |
| Error, very next command | 1.13° | 1.29° | 0.13° | 7.11° |
| Error, 1.7 s ahead (step 50) | 2.96° | 3.18° | 5.50° | 7.05° |
| Within 2° (all 50 steps) | 63.6% | 61.8% | 56.1% | 10.0% |
| Within 5° (all 50 steps) | 89.4% | 89.1% | 78.9% | 28.3% |
| Error on turns (target over 0.1 rad, 57% of frames) | 2.47° | 2.48° | 3.00° | 8.31° |
| Error on straights (under 0.02 rad, 10% of frames) | 1.86° | 1.99° | 2.75° | 5.04° |
| Right turn direction on curves | 97.1% | 97.2% | 94.2% | 88.3% |
| R² over 1.7 s | 0.77 | 0.77 | 0.64 | 0.00 |
| **Speed** error over 1.7 s | 0.041 m/s | 0.067 m/s | 0.023 m/s | 0.098 m/s |

Error by how far ahead it predicts (steering, degrees):

| Steps ahead (s) | 1 (0.03) | 10 (0.33) | 20 (0.67) | 30 (1.0) | 40 (1.33) | 50 (1.67) |
|---|---|---|---|---|---|---|
| With speed | 1.13 | 1.74 | 2.23 | 2.54 | 2.76 | 2.96 |
| Camera only | 1.29 | 1.76 | 2.27 | 2.62 | 2.91 | 3.18 |
| Repeat last command | 0.13 | 1.29 | 2.51 | 3.63 | 4.64 | 5.50 |

Both models beat "repeat last command" from about 0.55 s ahead onward. By 1.7 s ahead they are 42-46% more accurate.

Per test run (steering error over 1.7 s, degrees):

| Run | With speed | Camera only | Repeat last command |
|---|---|---|---|
| 11 | 1.75 | 1.90 | 2.31 |
| 22 | 1.63 | 1.62 | 2.05 |
| 27 | 3.06 | 3.20 | 4.34 |
| 34 | 2.16 | 2.21 | 2.66 |

Run 27 is the hardest for every method, including the simple rules, so it is a harder run rather than a model failure.

**What this means for next steps.** Since the camera already carries the steering signal, the next gains should come from the camera side: unfreezing the vision encoder with color-only augmentation, or predicting the path from `/odom` pose instead of raw commands. Neither is started. For speed, giving the model two frames or a short history would let it see motion; for now the car can take speed from a simple controller.

**Files.** `gcp/report_metrics.py PRED_NPZ [OUT_DIR] [LABEL]` makes the extra metrics and a per-run chart from the `pred_test_*.npz` file that `eval_test.py` saves. It needs matplotlib in the venv (`uv pip install --python lerobot/.venv/bin/python matplotlib`). `gcp/plot_compare.py` draws the two-run chart above (`docs/steering_error_vs_horizon.png`). Checkpoint, logs and metrics are kept locally in `outputs/gcp_camera_20261212/` (not in git). The VM was deleted after the run.

### 2026-12-10: GCP cleanup

After the run finished, the step-12,000 and step-20,000 checkpoints, training logs and score files were copied to `outputs/gcp_full_20261209/` (outside git). The VM `smolvla-train` and its 150 GB disk were then deleted, so nothing on the project keeps billing. The Cloud NAT routers and firewall rule were kept: they cost nothing without a VM, and keep `gcp/setup_vm.sh` working for the next run. Total compute for the smoke test and the full run was about 7.5 GPU-hours on a Spot L4, a few dollars of the $100 education credit.

### 2026-12-10 (later): Run finished to 20,000 steps

The run was resumed from the step-12,000 checkpoint (`--resume=true`, log `full_20261209-2235_resume.log`) and finished all 20,000 steps in another 2.4 h. Validation loss kept rising (0.594 at 13k → 0.664 at 20k), but validation steering error improved a little more:

| Checkpoint | Val loss | Val steering MAE, chunk (rad) | Val steering MAE, first step (rad) | Val speed MAE, chunk (m/s) |
|---|---|---|---|---|
| 12,000 | 0.551 | 0.0351 | 0.020 | 0.054 |
| 16,000 | 0.628 | 0.0342 | 0.018 | 0.053 |
| 20,000 | 0.664 | **0.0342** | **0.018** | 0.054 |

16k and 20k are tied, so the final checkpoint (20,000) is the model. Test score (all 17,343 test frames). This is the second time the test runs were scored, after step 12,000 above. Both checkpoints were chosen on validation only.

| Predictor | Steering MAE, chunk (rad) | Steering MAE, first step (rad) | Speed MAE, chunk (m/s) | Speed MAE, first step (m/s) |
|---|---|---|---|---|
| **SmolVLA, step 20,000** | **0.0398** | 0.020 | 0.041 | 0.025 |
| SmolVLA, step 12,000 | 0.0404 | 0.021 | 0.041 | 0.026 |
| Train-set mean action | 0.123 | 0.124 | 0.098 | 0.099 |
| Repeat the previous frame's command | 0.053 | 0.002 | 0.023 | 0.002 |

The last 8,000 steps changed test error by under 2%, so the model has converged on this data. Further gains need more or different data, not longer training.

### 2026-12-10: Full run results and test score

**Training.** `full_20261209-2235` was stopped at step 14,000 of 20,000 (7.9 passes over the train set, ~5 h). Validation loss was lowest at step 2,000 (0.283) and rose every check after that, while train loss kept falling. That pointed to overfitting, so the run was stopped.

**Choosing the checkpoint.** The flow-matching loss turned out to be a poor guide. `gcp/eval_test.py` scores a checkpoint in real units: from each frame the model predicts the next 50 actions (~1.7 s), and we take the mean absolute error against what the driver actually sent. On the validation runs (every 20th frame), steering error kept improving long after the validation loss started rising:

| Checkpoint | Val loss | Val steering MAE, 50-step chunk (rad) | Val steering MAE, first step (rad) | Val speed MAE, chunk (m/s) |
|---|---|---|---|---|
| 2,000 | 0.283 | 0.0418 | 0.031 | 0.051 |
| 4,000 | 0.311 | 0.0411 | 0.028 | 0.051 |
| 8,000 | 0.446 | 0.0357 | 0.022 | 0.054 |
| 12,000 | 0.551 | **0.0351** | **0.020** | 0.054 |

Step 12,000 was picked on validation steering error. The test runs were not used for this choice.

**Test score** (checkpoint 12,000, test runs 11, 22, 27, 34, all 17,343 frames, scored once):

| Predictor | Steering MAE, chunk (rad) | Steering MAE, first step (rad) | Speed MAE, chunk (m/s) | Speed MAE, first step (m/s) |
|---|---|---|---|---|
| **SmolVLA (camera + measured speed)** | **0.040** | 0.021 | 0.041 | 0.026 |
| Train-set mean action (no input) | 0.123 | 0.124 | 0.098 | 0.099 |
| Repeat the previous frame's command (no camera) | 0.053 | 0.002 | 0.023 | 0.002 |

Over the 1.7 s chunk the model's steering error is 3x lower than the train mean and 23% lower than holding the last command. That gap is what the camera adds, since holding the last command can't anticipate turns. Holding the last command still wins on the very next step and on speed: the model never sees the previous command, and the driver rarely changes the speed setting within a run. These are offline numbers against recorded driving. Closed-loop performance on the track is the next check.

The checkpoint (`checkpoints/012000/pretrained_model`), training log and eval JSONs are kept outside git (`outputs/`).

### 2026-12-09: GCP GPU smoke test and full run started

**Compute:** Google Cloud education credit ($100) on project `abstract-gizmo-517221-k3`. VM `smolvla-train`: Spot `g2-standard-8` (8 vCPU, 32 GB) + 1x NVIDIA L4 (23 GB), us-east1-c, Deep Learning VM image `common-cu129-ubuntu-2404-nvidia-580`, torch 2.11.0+cu128. On-demand L4 and T4 were out of capacity in every US zone, so this is a Spot VM: if Google reclaims it, it stops (disk kept) and training resumes from the last checkpoint. Columbia's org policy blocks public IPs, so the VM has none; it reaches GitHub/Hugging Face through Cloud NAT and is reached over IAP SSH. Setup is `gcp/setup_vm.sh`; training is `gcp/train.sh smoke|full`.

| Run | Setup | Speed | Train loss | Val loss | Result |
|---|---|---|---|---|---|
| `smoke_20261209-2230` | L4, batch 32, 200 steps | 2.0 steps/s | 0.73 (step 20) → 0.39 (step 200) | 0.319 (step 100), 0.320 (step 200) | Pass, checkpoint saved |
| `full_20261209-2235` | L4, batch 64, 20,000 steps, val every 1k, checkpoint every 2k | 1.09 s/step | 0.188 (4k) → 0.061 (14k) | 0.283 (2k, lowest) → 0.589 (13k) | Stopped at step 14,000, see 2026-12-10 |


**Data changes** (HF commit `dca8e6bb`, GitHub `10b32b4`)

1. **Run-level train/val/test split** (`splits.json`). First draft (val 05, 15, 26, 33; test 10, 22, 30, 38) was rejected: its test set had 39% full-speed frames vs 17% overall (97th percentile of 5,000 random 4-run test sets) and no hard-left steering. Replaced with val 06, 14, 30, 32 and test 11, 22, 27, 34, picked by searching for the split whose slow/medium/fast speed mix, steering mean/spread and hard-left share match the full dataset (table under [Data splits](#data-splits)).
2. **`observation.state` is now measured speed only.** Previous steering was removed because the steering command is unchanged from the previous frame 43% of the time, so copying it gave 0.002 rad test error with no camera. Only the parquet tables, `meta/info.json` and `meta/episodes` were rewritten; videos are unchanged. `convert_runs.py` was updated to produce the same state on a rebuild.
3. **`meta/stats.json` recomputed from the train split only** (`compute_train_stats.py`, 79 episodes, 114,182 frames), so val and test runs don't affect normalization. Image stats are untouched since SmolVLA doesn't normalize images.

**Smoke tests** (MacBook, Apple A18 Pro, MPS, batch 2, 20 steps, `lerobot/smolvla_base`)

| Run | Setup | Train loss (step 5 → 20) | Val loss (step 10 / 20) | Result |
|---|---|---|---|---|
| `smoke_mac` | first-draft split, 2-value state | 4.00 → 1.14 | 0.75 / 0.46 | Pass: 83 train / 11 val episodes, checkpoint saved |
| `smoke_mac2` | final split, speed-only state, train-only stats | 4.19 → 1.12 | 0.76 / 0.81 | Pass: 79 train / 11 val episodes, SmolVLA receives state as `(batch, 1)`, checkpoint saved |

Twenty steps only checks that the pipeline runs end to end; the val loss at this point is noise.

## Notes

- `/odom` reports speed with the opposite sign of the command, so the script negates it.
- Speed is capped at 0.5 m/s by the car's bridge, and steering trim is -0.12 on every run.
- The data includes intersections and turns, not just straight lane following. A single `"follow the lane"` task may be ambiguous at intersections.
- On first load, LeRobot may print `torchcodec` errors with newer ffmpeg versions. It falls back to PyAV and works fine.

## Acknowledgments

DitecT Lab, Columbia University: Prof. Xuan (Sharon) Di, PhD mentor Qi Gao.
Built on [LeRobot](https://github.com/huggingface/lerobot) and [SmolVLA](https://huggingface.co/lerobot/smolvla_base) by Hugging Face.
