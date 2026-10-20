"""Stage train_classifier - train the YOLOv8n-cls crop classifier (pothole / not_pothole), resumable.

Input: <crops_dir> from build_crops. Outputs: <runs_dir>/classifier/train/weights/{last,best}.pt.
Hyper-parameters: config.yaml `classifier:`. The optional severity model is in severity.py.
"""
from __future__ import annotations

import logging
from pathlib import Path

from ..common import path
from ..common.notify import Notifier
from ..common.training import train_yolo

LOG = logging.getLogger("pothole.classifier")
# ultralytics trainer.metrics keys reported in the progress e-mails
CLS_KEYS = {"top1_acc": "metrics/accuracy_top1", "top5_acc": "metrics/accuracy_top5"}
AUG_KEYS = ("hsv_h", "hsv_s", "hsv_v", "fliplr", "patience")


def classifier_train_args(cfg: dict, c: dict) -> dict:
    a = dict(epochs=int(c["epochs"]), imgsz=int(c["imgsz"]), batch=int(c["batch"]),
             workers=int(cfg["resources"]["workers"]), seed=0, plots=True, verbose=True)
    a.update({k: c[k] for k in AUG_KEYS if k in c})
    return a


def run_root(cfg: dict) -> Path:
    """<runs_dir>/classifier - the ultralytics project dir (run name `train`)."""
    return path(cfg, "runs_dir") / "classifier"


def best_weights(cfg: dict) -> Path:
    """Trained crop-classifier weights consumed by evaluate_calibrate and package."""
    return run_root(cfg) / "train" / "weights" / "best.pt"


def run(cfg: dict, notifier: Notifier | None) -> dict:
    c = cfg["classifier"]
    crops = path(cfg, "crops_dir")
    if not (crops / "train").is_dir():
        raise FileNotFoundError(f"{crops}/train missing - run build_crops first")
    return train_yolo(cfg, notifier, title="classifier", base=c["base"], data=str(crops),
                      run_root=run_root(cfg), train_args=classifier_train_args(cfg, c), keys=CLS_KEYS)
