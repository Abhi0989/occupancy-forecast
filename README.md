# Predictive BEV occupancy forecasting (PyTorch)

Predict future bird's-eye-view (BEV) occupancy grids from past frames, and compare models against a
copy-last-frame baseline. Includes a Streamlit dashboard.

## What is in here
- `data.py`: a synthetic driving world with 3 difficulty levels (ego-motion, turning and accelerating objects,
  static objects, sensor noise, late-appearing objects) and a loader for real nuScenes-mini LiDAR (untested, see status).
- `model.py`: U-Net (frames as channels) and ConvLSTM (recurrent over time, rolls forward to predict).
- `metrics.py`, `train.py`, `ablate.py`: IoU / precision / recall per prediction horizon, training, ablation grid.
- `app.py`: dashboard to view predictions, error maps, metrics and ablations, and to train models.

## Run
    pip install -r requirements.txt
    python train.py --model unet --difficulty 1 --epochs 8
    python train.py --model convlstm --difficulty 2 --epochs 8
    python ablate.py --epochs 8            # writes results/ablation.csv
    python -m streamlit run app.py

## Status
- [x] Synthetic world, U-Net, ConvLSTM, metrics, ablation script, dashboard
- [ ] Real LiDAR: `NuScenesBEV` (ego-motion compensation written, not yet tested on nuScenes-mini)
- [ ] Results on real data, error analysis by distance and occlusion
- [ ] Next: camera input, semantic classes, CARLA

Results on synthetic data only show that the pipeline works. They are not results on real driving data.
