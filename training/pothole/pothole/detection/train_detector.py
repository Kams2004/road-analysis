"""Stage train_detector - train the YOLOv8n pothole detector on CPU (resumable from last.pt).

Outputs: <runs_dir>/detector/train/weights/{last,best}.pt (+ .done marker, pipeline_info.json).
Hyper-parameters: config.yaml `detector:`.
"""
from __future__ import annotations

from pathlib import Path

from ..common import path
from ..common.notify import Notifier
from ..common.training import train_yolo

# ultralytics trainer.metrics keys reported in the progress e-mails
DET_KEYS = {"mAP50": "metrics/mAP50(B)", "mAP50-95": "metrics/mAP50-95(B)",
            "precision": "metrics/precision(B)", "recall": "metrics/recall(B)"}
AUG_KEYS = ("hsv_h", "hsv_s", "hsv_v", "fliplr", "flipud", "degrees", "translate", "scale", "shear",
            "perspective", "mosaic", "mixup", "close_mosaic", "optimizer", "patience",
            # optional (not in config.yaml; used by fine-tuning overlays such as overlays/finetune_cameroon.yaml)
            "multi_scale", "lr0", "lrf", "warmup_epochs", "cos_lr", "freeze")


def run_root(cfg: dict) -> Path:
    """<runs_dir>/detector - the ultralytics project dir (run name `train`)."""
    return path(cfg, "runs_dir") / "detector"


def best_weights(cfg: dict) -> Path:
    """Trained detector weights consumed by build_crops, evaluate_calibrate and package."""
    return run_root(cfg) / "train" / "weights" / "best.pt"


def run(cfg: dict, notifier: Notifier | None) -> dict:
    d = cfg["detector"]
    data = path(cfg, "dataset_dir") / "data.yaml"
    if not data.exists():
        raise FileNotFoundError(f"{data} missing - run verify_convert first")
    args = dict(epochs=int(d["epochs"]), imgsz=int(d["imgsz"]), batch=int(d["batch"]),
                workers=int(cfg["resources"]["workers"]), cache=d.get("cache", False), seed=0,
                plots=True, verbose=True, val=True)
    args.update({k: d[k] for k in AUG_KEYS if k in d})
    return train_yolo(cfg, notifier, title="detector", base=d["base"], data=str(data),
                      run_root=run_root(cfg), train_args=args, keys=DET_KEYS)
