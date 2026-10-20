"""Stage 3 - train the YOLOv8n traffic_sign / traffic_light detector on CPU (resumable).
Outputs: <runs_dir>/detector/train/ (weights/best.pt, results.csv, plots)."""
from __future__ import annotations

from ..common import path
from ..common.notify import Notifier
from ..common.training import DET_KEYS, train_yolo

AUG_KEYS = ("hsv_h", "hsv_s", "hsv_v", "fliplr", "flipud", "degrees", "translate", "scale", "shear",
            "perspective", "mosaic", "mixup", "close_mosaic", "optimizer", "patience")


def train_args(cfg: dict) -> dict:
    d = cfg["detector"]
    args = dict(epochs=int(d["epochs"]), imgsz=int(d["imgsz"]), batch=int(d["batch"]),
                workers=int(cfg["resources"]["workers"]), cache=d.get("cache", False), seed=0,
                plots=True, verbose=True, val=True)
    args.update({k: d[k] for k in AUG_KEYS if k in d})
    args["fliplr"] = float(d.get("fliplr", 0.0))  # explicit: ultralytics' default would be 0.5
    return args


def run(cfg: dict, notifier: Notifier | None) -> dict:
    data = path(cfg, "dataset_dir") / "data.yaml"
    if not data.exists():
        raise FileNotFoundError(f"{data} missing - run verify_convert first")
    return train_yolo(cfg, notifier, title="detector", base=cfg["detector"]["base"], data=str(data),
                      run_root=path(cfg, "runs_dir") / "detector", train_args=train_args(cfg), keys=DET_KEYS)
