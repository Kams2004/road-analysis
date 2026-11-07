"""Classifier-only evaluation: P(pothole) of crops and accuracy / precision / recall on <crops_dir>/test."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..common.utils import device_for


def classifier_probs(model, images: list, batch: int = 32, imgsz: int = 224) -> np.ndarray:
    """P(pothole) for a list of PIL images / paths."""
    names = {v: k for k, v in model.names.items()}
    pi = names["pothole"]
    out = []
    for i in range(0, len(images), batch):
        for r in model.predict(images[i:i + batch], imgsz=imgsz, device=device_for(), verbose=False):
            out.append(float(r.probs.data[pi]))
    return np.array(out, float)


def eval_classifier_crops(model, crops_test: Path, imgsz: int = 224) -> dict:
    files, y = [], []
    for cls, lab in (("pothole", 1), ("not_pothole", 0)):
        fs = sorted((crops_test / cls).glob("*.jpg"))
        files += [str(f) for f in fs]
        y += [lab] * len(fs)
    if not files:
        return {}
    p = classifier_probs(model, files, imgsz=imgsz)
    y = np.array(y)
    pred = p >= 0.5
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"accuracy": round(float((pred == (y == 1)).mean()), 4), "precision": round(prec, 4),
            "recall": round(rec, 4), "f1": round(2 * prec * rec / (prec + rec) if prec + rec else 0.0, 4),
            "n": len(y), "n_pothole": int(y.sum())}
