"""Stage 5 - train the YOLOv8n-cls sign classifier on the crops (resumable).
Outputs: <runs_dir>/classifier/train/ (weights/best.pt, results.csv, plots)."""
from __future__ import annotations

from ..common import path
from ..common.notify import Notifier
from ..common.training import CLS_KEYS, train_yolo

AUG_KEYS = ("hsv_h", "hsv_s", "hsv_v", "fliplr", "flipud", "degrees", "translate", "scale", "erasing",
            "auto_augment", "patience")


def train_args(cfg: dict) -> dict:
    c = cfg["classifier"]
    a = dict(epochs=int(c["epochs"]), imgsz=int(c["imgsz"]), batch=int(c["batch"]),
             workers=int(cfg["resources"]["workers"]), seed=0, plots=True, verbose=True)
    a.update({k: c[k] for k in AUG_KEYS if k in c})
    a["fliplr"] = float(c.get("fliplr", 0.0))  # explicit: a flip turns keep_left into keep_right
    return a


def run(cfg: dict, notifier: Notifier | None) -> dict:
    crops = path(cfg, "crops_dir")
    if not (crops / "train").is_dir():
        raise FileNotFoundError(f"{crops}/train missing - run build_crops first")
    return train_yolo(cfg, notifier, title="classifier", base=cfg["classifier"]["base"], data=str(crops),
                      run_root=path(cfg, "runs_dir") / "classifier", train_args=train_args(cfg), keys=CLS_KEYS)
