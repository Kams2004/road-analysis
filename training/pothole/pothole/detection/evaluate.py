"""Detector-only evaluation: ultralytics val on the TEST split and greedy prediction <-> GT matching
(the matching feeds the two-stage calibration in pothole.evaluation)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..common import path
from ..common.boxes import iou_matrix
from ..common.utils import device_for


def match_predictions(pred_xyxy: np.ndarray, pred_conf: np.ndarray, gt_xyxy: np.ndarray, iou_thr: float):
    """Greedy (by confidence) one-to-one matching. Returns (tp bool array, gt index or -1)."""
    n = len(pred_conf)
    tp = np.zeros(n, bool)
    gid = -np.ones(n, int)
    if not n or not len(gt_xyxy):
        return tp, gid
    ious = iou_matrix(pred_xyxy, gt_xyxy)
    used = set()
    for i in np.argsort(-pred_conf):
        order = np.argsort(-ious[i])
        for j in order:
            if ious[i, j] < iou_thr:
                break
            if j not in used:
                used.add(int(j))
                tp[i], gid[i] = True, int(j)
                break
    return tp, gid


def evaluate_detector(det_model, cfg: dict, out: Path) -> dict:
    """mAP / precision / recall of the detector on the TEST split; plots in <out>/detector_test."""
    ds = path(cfg, "dataset_dir")
    v = det_model.val(data=str(ds / "data.yaml"), split="test", imgsz=int(cfg["detector"]["imgsz"]),
                      batch=int(cfg["detector"]["batch"]), device=device_for(cfg), workers=int(cfg["resources"]["workers"]),
                      project=str(out), name="detector_test", exist_ok=True, plots=True, verbose=False)
    return {"mAP50": round(float(v.box.map50), 4), "mAP50_95": round(float(v.box.map), 4),
            "precision": round(float(v.box.mp), 4), "recall": round(float(v.box.mr), 4)}
