"""Turns results/ablation.csv into Markdown tables you can paste into the README.
Usage: python make_report.py   (run `python ablate.py --epochs 8` first)"""
import pandas as pd

d = pd.read_csv("results/ablation.csv")
g = d.groupby(["difficulty", "model", "past_frames"]).agg(iou=("iou_mean", "mean"), std=("iou_mean", "std"), baseline=("baseline_iou", "mean")).reset_index()
for diff, sub in g.groupby("difficulty"):
    print(f"\n### Difficulty {diff}\n")
    print("| Model | Past frames | Mean IoU | Std over seeds | Copy-last-frame IoU | Gain over baseline |")
    print("|---|---|---|---|---|---|")
    for _, r in sub.iterrows():
        s = "n/a" if pd.isna(r["std"]) else f"{r['std']:.3f}"
        print(f"| {r['model']} | {int(r['past_frames'])} | {r['iou']:.3f} | {s} | {r['baseline']:.3f} | {r['iou']-r['baseline']:+.3f} |")
