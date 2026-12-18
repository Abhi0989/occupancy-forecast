import argparse, json, os, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from data import SyntheticBEV, NuScenesBEV
from model import build
from metrics import confusion, summarize, baseline_logits

def evaluate(m, loader, future):
    m.eval(); tot = [torch.zeros(future) for _ in range(3)]; base = [torch.zeros(future) for _ in range(3)]
    with torch.no_grad():
        for x, y in loader:
            for acc, lg in ((tot, m(x)), (base, baseline_logits(x, future))):
                for a, b in zip(acc, confusion(lg, y)): a += b
    return summarize(*tot), summarize(*base)

def run(model="unet", difficulty=1, past=4, future=3, epochs=10, bs=16, lr=1e-3, n=600, data="synthetic", root=None, seed=0, out="results", verbose=True):
    torch.manual_seed(seed)
    if data == "synthetic":
        ds = SyntheticBEV(n=n, past=past, future=future, difficulty=difficulty, seed=seed)
        nv = max(1, len(ds) // 5); tr, va = random_split(ds, [len(ds) - nv, nv], generator=torch.Generator().manual_seed(seed))
    else:                                                          # split by SCENE so neighbouring frames never leak
        full = NuScenesBEV(root, past=past, future=future); sc = sorted(set(full.scene_of)); val_sc = set(sc[-max(1, len(sc) // 5):])
        tr = torch.utils.data.Subset(full, [i for i, s in enumerate(full.scene_of) if s not in val_sc])
        va = torch.utils.data.Subset(full, [i for i, s in enumerate(full.scene_of) if s in val_sc])
    tl, vl = DataLoader(tr, bs, shuffle=True), DataLoader(va, bs)
    m = build(model, past, future); opt = torch.optim.Adam(m.parameters(), lr); pw = torch.tensor(10.0)
    for ep in range(epochs):
        m.train()
        for x, y in tl:
            loss = F.binary_cross_entropy_with_logits(m(x), y, pos_weight=pw); opt.zero_grad(); loss.backward(); opt.step()
        res, base = evaluate(m, vl, future)
        if verbose: print(f"epoch {ep+1}: loss {loss.item():.3f}  IoU {model} {res['iou_mean']:.3f}  baseline {base['iou_mean']:.3f}", flush=True)
    os.makedirs(out, exist_ok=True); tag = f"{model}_d{difficulty}_p{past}"
    torch.save({"state": m.state_dict(), "model": model, "past": past, "future": future, "difficulty": difficulty}, f"{out}/{tag}.pt")
    rec = {"model": model, "difficulty": difficulty, "past": past, "future": future, "epochs": epochs, "n": n, "seed": seed, "result": res, "baseline": base}
    json.dump(rec, open(f"{out}/{tag}.json", "w"), indent=1); return rec

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unet", choices=["unet", "convlstm"]); ap.add_argument("--difficulty", type=int, default=1, choices=[0, 1, 2])
    ap.add_argument("--past", type=int, default=4); ap.add_argument("--future", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n", type=int, default=600); ap.add_argument("--data", default="synthetic"); ap.add_argument("--root", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); run(**vars(a))
