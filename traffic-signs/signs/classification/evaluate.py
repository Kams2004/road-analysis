"""Classifier evaluation on the TEST crops: top-1 / top-5, per-class precision / recall, confusion matrix
(PNG + CSV) and how often each not_a_sign sub-category (person, plate, tree, ...) is mistaken for a sign."""
from __future__ import annotations

import csv
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

LOG = logging.getLogger("signs.cls_eval")


def class_names(model) -> list[str]:
    return [model.names[i] for i in range(len(model.names))]


def predict_probs(model, images: list, imgsz: int, batch: int = 64) -> np.ndarray:
    """(N, C) class probabilities (model.names order) for PIL images or paths."""
    out = []
    for i in range(0, len(images), batch):
        for r in model.predict(images[i:i + batch], imgsz=imgsz, device="cpu", verbose=False):
            out.append(r.probs.data.cpu().numpy().astype(float))
    n = len(model.names)
    return np.array(out, float).reshape(-1, n)


def list_test_crops(crops_dir: Path, names: list[str]) -> tuple[list[str], np.ndarray, list[str]]:
    """Files, label indices and not_a_sign sub-category (from crops.csv) of the test split."""
    cat = {}
    meta = crops_dir / "crops.csv"
    if meta.exists():
        with open(meta, newline="") as f:
            for r in csv.DictReader(f):
                if r["split"] == "test":
                    cat[r["file"]] = r.get("category") or ""
    files, y, cats = [], [], []
    idx = {n: i for i, n in enumerate(names)}
    for n in names:
        d = crops_dir / "test" / n
        for p in sorted(d.glob("*.jpg")) if d.is_dir() else []:
            if p.name.startswith("placeholder_"):
                continue  # copied from train only so that the class folder is not empty
            files.append(str(p))
            y.append(idx[n])
            cats.append(cat.get(p.name, ""))
    return files, np.array(y, int), cats


def classification_metrics(P: np.ndarray, y: np.ndarray, names: list[str]) -> dict:
    n = len(names)
    if not len(y):
        return {"n": 0}
    top1 = P.argmax(1)
    k = min(5, n)
    topk = np.argsort(-P, axis=1)[:, :k]
    cm = np.zeros((n, n), int)
    for t, p in zip(y, top1):
        cm[t, p] += 1
    per = {}
    for i, c in enumerate(names):
        tp = int(cm[i, i])
        pp, sup = int(cm[:, i].sum()), int(cm[i].sum())
        per[c] = {"precision": round(tp / pp, 4) if pp else None, "recall": round(tp / sup, 4) if sup else None,
                  "support": sup}
    return {"n": int(len(y)), "top1_acc": round(float((top1 == y).mean()), 4),
            "top5_acc": round(float((topk == y[:, None]).any(1).mean()), 4),
            "per_class": per, "confusion_matrix": cm.tolist()}


def save_confusion(cm, names: list[str], png: Path, csv_path: Path) -> None:
    cm = np.asarray(cm, int)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred", *names])
        for i, n in enumerate(names):
            w.writerow([n, *cm[i].tolist()])
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        s = max(6, 0.28 * len(names) + 3)
        fig, ax = plt.subplots(figsize=(s, s))
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
        ax.set_yticks(range(len(names)), names, fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title("Classifier confusion matrix (TEST, row-normalised)")
        fig.tight_layout()
        fig.savefig(png, dpi=120)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        LOG.warning("confusion matrix PNG not written: %s", e)


def not_a_sign_confusions(P: np.ndarray, y: np.ndarray, cats: list[str], names: list[str],
                          reject: str = "not_a_sign") -> dict:
    """For not_a_sign test crops: per sub-category, how many the classifier called a sign (and which)."""
    if reject not in names or not len(y):
        return {}
    ri = names.index(reject)
    top1 = P.argmax(1)
    out: dict = defaultdict(lambda: {"n": 0, "predicted_as_sign": 0, "as": Counter()})
    for t, p, c in zip(y, top1, cats):
        if t != ri:
            continue
        d = out[c or "unspecified"]
        d["n"] += 1
        if p != ri:
            d["predicted_as_sign"] += 1
            d["as"][names[p]] += 1
    return {k: {"n": v["n"], "predicted_as_sign": v["predicted_as_sign"],
                "rate": round(v["predicted_as_sign"] / v["n"], 4) if v["n"] else 0.0,
                "top_confusions": dict(v["as"].most_common(3))} for k, v in sorted(out.items())}
