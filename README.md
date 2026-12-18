# Predictive Bird's-Eye-View Occupancy Forecasting (PyTorch)

Given the last few bird's-eye-view (BEV) occupancy grids around a moving vehicle, predict the occupancy of the next
three grids. The project compares two architectures (U-Net and ConvLSTM) against a copy-last-frame baseline, on a
synthetic driving world with three difficulty levels, and includes an ablation script and a Streamlit dashboard to
inspect predictions and errors. A loader for real nuScenes-mini LiDAR is written but not yet validated.

It is a small research prototype built to learn the building blocks behind predictive occupancy and world models for
autonomous driving. It is **not** a state-of-the-art system, and results on synthetic data are not results on real
driving data.

## Contents
1. [Problem](#1-problem)
2. [Data](#2-data)
3. [Models](#3-models)
4. [Training and evaluation](#4-training-and-evaluation)
5. [Dashboard](#5-dashboard)
6. [Quick start](#6-quick-start)
7. [Results](#7-results)
8. [Limitations](#8-limitations)
9. [Roadmap](#9-roadmap)
10. [Project structure](#10-project-structure)
11. [References](#11-references)

## 1. Problem
An occupancy grid is a 2D map around the vehicle (the ego frame) where each cell is 1 if something occupies it and
0 otherwise. A driving system needs to know not only what is occupied now but what will be occupied soon.

- **Input:** the past `P` grids, shape `(P, H, W)`, with `P` in {2, 4, 6}.
- **Output:** the next `F = 3` grids, shape `(F, H, W)`, as per-cell probabilities.
- **Why it is hard:** the vehicle itself moves and turns, so even static objects shift between frames; other objects
  accelerate and turn; objects appear after being hidden; and the input is noisy.

## 2. Data

### 2.1 Synthetic world (`SyntheticBEV` in `data.py`)
Every scene is generated from a seed, so every sample is reproducible. The grid is 64 x 64 cells at 0.5 m per cell,
which covers 32 m x 32 m centred on the ego vehicle. Time step: 0.5 s. All objects are rendered in the **ego frame**,
so ego motion changes the picture exactly as it would in real sensor data.

| Level | What is simulated |
|---|---|
| 0 | Dynamic objects move on straight lines at constant speed. The ego vehicle stands still. |
| 1 | The ego vehicle drives (2 to 8 m/s) and turns (yaw rate up to 0.15 rad/s). Dynamic objects (3 to 6 per scene, speed 0 to 6 m/s) accelerate (up to 1 m/s^2) and turn (up to 0.25 rad/s). 2 to 5 static objects such as parked cars or walls are added. |
| 2 | Everything in level 1, plus sensor noise on the **inputs only** (15 % of occupied cells are dropped, 0.4 % false hits are added) and objects that become visible at a random frame. Targets stay clean. |

### 2.2 Real LiDAR (`NuScenesBEV` in `data.py`)
Projects LiDAR sweeps from nuScenes-mini onto a 128 x 128 grid covering +-40 m. Each past sweep is transformed into the
ego frame of the **last past frame** using the ego pose and the sensor calibration, so static objects stay in the same cell.
The train and validation split is made **by scene**, so neighbouring frames cannot leak across the split.
Status: written against the devkit API, **not yet run or validated on real data** (see Limitations).

## 3. Models

### 3.1 Baseline: copy last frame
Predicts that the next three grids equal the last input grid. It is strong when nothing moves and weak when the ego
vehicle moves, which is why it is the reference for every number in this project.

### 3.2 U-Net (`UNet` in `model.py`)
The past frames are stacked as input channels. Three encoder levels (32, 64, 128 channels; 3x3 convolution, batch
normalisation, ReLU) with two 2x2 max-pooling steps, a decoder with two transposed-convolution up-steps and skip
connections, and a 1x1 convolution that outputs `F` channels of logits, one per future step. Time is handled as channels,
so the model sees all past frames at once but has no explicit notion of order.

### 3.3 ConvLSTM (`ConvLSTMNet` in `model.py`)
A shared convolutional encoder (1 to 16 channels, 2x2 pooling, 16 to 32 channels) processes each past frame at half
resolution. A ConvLSTM cell (32 hidden channels) reads the encoded frames one by one and builds a memory of the motion.
It is then rolled forward `F` steps with zero input, and each step is decoded with a transposed convolution, a
convolution block and a 1x1 head. Time is handled explicitly. Predicted frames are not fed back into the model.

## 4. Training and evaluation
- **Loss:** binary cross-entropy on logits with `pos_weight = 10`, because only a few percent of cells are occupied.
- **Optimiser:** Adam, learning rate 1e-3, batch size 16. Default 600 samples per run, split 80 % training and 20 % validation.
- **Metrics** (per future step, threshold 0.5): intersection over union (IoU), precision and recall, accumulated over the
  whole validation set (not averaged per sample).
- **Reproducibility:** seeds control both data generation and training. Every run writes `results/<model>_d<level>_p<past>.json`
  and a checkpoint to `results/`.
- **Ablation** (`ablate.py`): model (2) x difficulty (3) x past frames (3) x seeds. `make_report.py` turns the CSV into Markdown tables.

## 5. Dashboard
`python -m streamlit run app.py` opens four tabs:
- **Prediction viewer:** the input frames, then truth, predicted probability and an error map per future step
  (green = hit, red = false alarm, orange = miss), with the IoU per step compared with the baseline.
- **Metrics:** IoU, precision and recall per horizon on 100 new scenes the model has never seen, with an adjustable threshold.
- **Ablation:** the table and charts from `results/ablation.csv`.
- **Train a model:** choose model, difficulty, past frames and epochs, and train in the browser on CPU.

### Screenshots
All screenshots show models trained and evaluated on **synthetic data** (see Limitations).

**Prediction viewer: inputs and ground truth.** The four past frames (t-3 to t-0) with the sensor noise of difficulty 2 (dropped cells and false hits), and the true future occupancy for t+1 to t+3.

![Prediction viewer: past frames and ground truth](docs/prediction-viewer-inputs.png)

**Prediction viewer: probabilities and error map.** Predicted probability for each future step and the error map (green = hit, red = false alarm, orange = missed), with the IoU of each step and its difference to the copy-last-frame baseline. Here: ConvLSTM trained on difficulty 2, scene 0. Note how the prediction becomes blurrier and the IoU falls with the horizon (0.328 at t+1, 0.310 at t+2, 0.147 at t+3).

![Prediction viewer: predicted probability and error map](docs/prediction-viewer-error-map.png)

**Metrics tab.** Held-out evaluation on 100 new synthetic scenes: IoU per horizon for the model and for the baseline, plus precision and recall. This run evaluates the ConvLSTM trained on difficulty 2 on difficulty 1 scenes, so it also shows how it behaves on a different difficulty. Recall is high at t+1 and falls with the horizon, while precision stays lower, so the model over-predicts occupied space.

![Metrics: IoU per horizon, precision and recall](docs/metrics-tab.png)

**Train a model tab.** Model, difficulty, number of past frames and epochs can be chosen and trained in the browser.

![Train a model tab](docs/train-tab.png)

## 6. Quick start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python train.py --model unet --difficulty 1 --epochs 8
python train.py --model convlstm --difficulty 2 --epochs 8
python ablate.py --epochs 8 --seeds 3     # about 1 hour on a laptop CPU for 3 seeds
python make_report.py                     # prints the results tables
python -m streamlit run app.py
```
Real data (separate step, the devkit needs a compatible Python): see the comments at the bottom of `requirements.txt`, then
`python train.py --data nuscenes --root /path/to/nuscenes`.

## 7. Results
Results are produced by `ablate.py` and printed by `make_report.py`. Paste the tables here once you have run them.
Report mean and standard deviation over several seeds, and always show the copy-last-frame baseline next to the models.

<!-- RESULTS: paste the output of `python make_report.py` here -->

Reading guide: a model that does not beat the baseline on level 0 has not learned motion. The gain over the baseline
on levels 1 and 2 shows whether it handles ego-motion and noise.

## 8. Limitations
- **Synthetic data only so far.** Good numbers here show that the pipeline works, not that the models would work on real driving.
- Objects are axis-aligned rectangles without rotation, and there is no occlusion model.
- `NuScenesBEV` marks a cell occupied if **any** LiDAR point falls in it, including ground returns, and treats unseen space
  as empty. A height filter and a visibility mask are needed for meaningful real-data results.
- LiDAR hits are not true occupancy: empty-looking space may simply not have been observed.
- The ConvLSTM is not fed its own predictions, and neither model gives calibrated uncertainty.
- Only IoU, precision and recall are measured. There are no distance-binned or class-specific metrics yet.

## 9. Roadmap
- [x] Synthetic world with three difficulty levels, U-Net, ConvLSTM, metrics, ablation script, dashboard
- [ ] Validate `NuScenesBEV` on nuScenes-mini (plot grids, check that parked cars stay in one cell)
- [ ] Add a height filter and a visibility mask, then train and evaluate on real data
- [ ] Error analysis by distance, speed and occlusion
- [ ] Temporal models with feedback of predictions, or a small transformer over time
- [ ] Camera input and semantic classes; simulation in CARLA

## 10. Project structure
```
data.py          synthetic world and nuScenes loader
model.py         U-Net and ConvLSTM
metrics.py       confusion counts, IoU / precision / recall, baseline
train.py         training and evaluation (CLI and importable)
ablate.py        ablation grid over model, difficulty and past frames
make_report.py   ablation CSV to Markdown tables
app.py           Streamlit dashboard
requirements.txt dependencies
```

## 11. References
- O. Ronneberger, P. Fischer, T. Brox. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015.
- X. Shi et al. Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting. NeurIPS 2015.
- H. Caesar et al. nuScenes: A Multimodal Dataset for Autonomous Driving. CVPR 2020.
