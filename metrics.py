import torch

def confusion(logits, y, thr=0.5):
    p = (torch.sigmoid(logits) > thr).float()
    tp = (p * y).sum((0, 2, 3)); fp = (p * (1 - y)).sum((0, 2, 3)); fn = ((1 - p) * y).sum((0, 2, 3))
    return tp, fp, fn                                              # per future step

def summarize(tp, fp, fn):
    iou = tp / (tp + fp + fn).clamp(min=1); prec = tp / (tp + fp).clamp(min=1); rec = tp / (tp + fn).clamp(min=1)
    return {"iou": iou.tolist(), "precision": prec.tolist(), "recall": rec.tolist(), "iou_mean": iou.mean().item()}

def baseline_logits(x, future):
    """Copy-last-frame baseline as logits (+10 where occupied, -10 elsewhere)."""
    return (x[:, -1:].repeat(1, future, 1, 1) * 20 - 10)
