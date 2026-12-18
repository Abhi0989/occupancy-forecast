"""Runs a small ablation (model x difficulty x number of past frames) and writes results/ablation.csv.
Usage: python ablate.py --epochs 8 [--seeds 3]"""
import argparse, csv, itertools, os
from train import run

ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--n", type=int, default=600); ap.add_argument("--seeds", type=int, default=1)
a = ap.parse_args(); os.makedirs("results", exist_ok=True); rows = []
for model, diff, past, seed in itertools.product(["unet", "convlstm"], [0, 1, 2], [2, 4, 6], range(a.seeds)):
    r = run(model=model, difficulty=diff, past=past, epochs=a.epochs, n=a.n, seed=seed, verbose=False)
    row = {"model": model, "difficulty": diff, "past_frames": past, "seed": seed, "iou_mean": round(r["result"]["iou_mean"], 4),
           "baseline_iou": round(r["baseline"]["iou_mean"], 4)}
    row.update({f"iou_t{k+1}": round(v, 4) for k, v in enumerate(r["result"]["iou"])}); rows.append(row); print(row, flush=True)
with open("results/ablation.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
