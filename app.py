"""Streamlit dashboard: python -m streamlit run app.py"""
import glob, json, os
import numpy as np, pandas as pd, streamlit as st, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from data import SyntheticBEV
from model import build
from metrics import confusion, summarize, baseline_logits

st.set_page_config(page_title="BEV occupancy forecasting", layout="wide")
st.title("Predictive BEV occupancy: model explorer")
RES = "results"; os.makedirs(RES, exist_ok=True)

@st.cache_resource
def load(path):
    ck = torch.load(path, map_location="cpu"); m = build(ck["model"], ck["past"], ck["future"]); m.load_state_dict(ck["state"]); m.eval(); return m, ck

ckpts = sorted(glob.glob(f"{RES}/*.pt"))
tab_view, tab_metrics, tab_abl, tab_train = st.tabs(["Prediction viewer", "Metrics", "Ablation", "Train a model"])

with tab_train:
    st.write("Train a small model on the synthetic world. It is saved in `results/` and shows up in the other tabs.")
    c1, c2, c3, c4 = st.columns(4)
    model = c1.selectbox("Model", ["unet", "convlstm"]); diff = c2.selectbox("Difficulty", [0, 1, 2], index=1, help="0 straight motion, 1 ego motion + turns + static objects, 2 + sensor noise and late-appearing objects")
    past = c3.selectbox("Past frames", [2, 4, 6], index=1); epochs = c4.slider("Epochs", 1, 20, 6)
    if st.button("Train"):
        from train import run
        with st.spinner("Training on CPU..."):
            r = run(model=model, difficulty=diff, past=past, epochs=epochs, n=500, verbose=False)
        st.success(f"Done. Mean IoU {r['result']['iou_mean']:.3f} vs baseline {r['baseline']['iou_mean']:.3f}. Reload the page to see it in the other tabs.")

if not ckpts:
    for t in (tab_view, tab_metrics): t.info("No trained model yet. Go to 'Train a model', or run `python train.py` in a terminal.")
else:
    with st.sidebar:
        st.header("Selection")
        path = st.selectbox("Checkpoint", ckpts, format_func=os.path.basename)
        m, ck = load(path); past, future = ck["past"], ck["future"]
        st.caption(f"model: {ck['model']}, difficulty: {ck['difficulty']}, past: {past}, future: {future}")
        data_diff = st.selectbox("Evaluate on difficulty", [0, 1, 2], index=int(ck["difficulty"]))
        thr = st.slider("Occupancy threshold", 0.1, 0.9, 0.5, 0.05)
        idx = st.slider("Sample", 0, 99, 0)
    ds = SyntheticBEV(n=100, past=past, future=future, difficulty=data_diff, seed=123)     # seed 123 = never seen in training
    x, y = ds[idx]
    with torch.no_grad(): prob = torch.sigmoid(m(x[None]))[0]
    pred = (prob > thr).float()
    with tab_view:
        st.subheader("Past frames (input)")
        fig, ax = plt.subplots(1, past, figsize=(2.2 * past, 2.4))
        for i, a in enumerate(np.atleast_1d(ax)): a.imshow(x[i], cmap="gray_r", origin="lower"); a.set_title(f"t-{past-1-i}"); a.axis("off")
        st.pyplot(fig); plt.close(fig)
        st.subheader("Future: ground truth, prediction and error map")
        cm = ListedColormap(["white", "#2e9d4f", "#d63a3a", "#e6a817"])         # none, TP, FP, FN
        fig, ax = plt.subplots(3, future, figsize=(2.6 * future, 8))
        ax = np.array(ax).reshape(3, future)
        for t in range(future):
            err = (pred[t] * y[t]) * 1 + (pred[t] * (1 - y[t])) * 2 + ((1 - pred[t]) * y[t]) * 3
            ax[0, t].imshow(y[t], cmap="gray_r", origin="lower"); ax[0, t].set_title(f"truth t+{t+1}")
            ax[1, t].imshow(prob[t], cmap="viridis", origin="lower", vmin=0, vmax=1); ax[1, t].set_title(f"predicted probability t+{t+1}")
            ax[2, t].imshow(err, cmap=cm, vmin=0, vmax=3, origin="lower"); ax[2, t].set_title("green hit, red false, orange missed", fontsize=7)
            for r in range(3): ax[r, t].axis("off")
        st.pyplot(fig); plt.close(fig)
        s = summarize(*confusion(pred[None] * 20 - 10, y[None]))
        sb = summarize(*confusion(baseline_logits(x[None], future), y[None]))
        c = st.columns(future)
        for t in range(future): c[t].metric(f"IoU t+{t+1}", f"{s['iou'][t]:.3f}", f"{s['iou'][t]-sb['iou'][t]:+.3f} vs copy-last-frame")
    with tab_metrics:
        loader = torch.utils.data.DataLoader(ds, 20)
        tot = [torch.zeros(future) for _ in range(3)]; bt = [torch.zeros(future) for _ in range(3)]
        with torch.no_grad():
            for xb, yb in loader:
                lg = m(xb); bl = baseline_logits(xb, future)
                lg = torch.logit(torch.sigmoid(lg).clamp(1e-6, 1 - 1e-6)) - float(np.log(thr / (1 - thr)))      # apply the chosen threshold
                for a, b in zip(tot, confusion(lg, yb, 0.5)): a += b
                for a, b in zip(bt, confusion(bl, yb)): a += b
        r, b = summarize(*tot), summarize(*bt)
        st.subheader(f"Held-out evaluation on 100 new synthetic scenes (difficulty {data_diff})")
        df = pd.DataFrame({"horizon": [f"t+{t+1}" for t in range(future)], "IoU model": r["iou"], "IoU copy-last-frame": b["iou"],
                           "precision": r["precision"], "recall": r["recall"]}).set_index("horizon")
        st.line_chart(df[["IoU model", "IoU copy-last-frame"]]); st.dataframe(df.style.format("{:.3f}"))
        st.caption("Synthetic data only. Do not report these numbers as results on real driving data.")

with tab_abl:
    f = f"{RES}/ablation.csv"
    if not os.path.exists(f): st.info("Run `python ablate.py --epochs 8` to create the ablation table.")
    else:
        d = pd.read_csv(f); st.dataframe(d)
        g = d.groupby(["model", "difficulty", "past_frames"]).iou_mean.mean().reset_index()
        for diff in sorted(g.difficulty.unique()):
            sub = g[g.difficulty == diff].pivot(index="past_frames", columns="model", values="iou_mean"); st.write(f"Difficulty {diff}: mean IoU by number of past frames"); st.bar_chart(sub)
