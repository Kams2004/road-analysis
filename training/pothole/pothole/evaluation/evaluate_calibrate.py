"""Stage evaluate_calibrate - evaluate detector + classifier on the TEST split and calibrate decision thresholds.

Decision policy: see pothole/evaluation/policy.py (mirrors the backend's ai_validation; "automatic" and "assisted").
Thresholds: detector card -> detector confidence, classifier card -> P(pothole) of the API-identical crop.
Calibration on TEST (automatic mode): precision(cls_p >= cls.auto_accept, among det_conf >= det.auto_reject)
>= target_precision, and det reject + cls reject (cls_p <= auto_reject) lose <= max_recall_loss (absolute) of the
recall reachable at det_conf_min. det.auto_accept is the detector-alone threshold reaching target precision
(used by the backend's assisted mode and when no classifier is installed). Both modes are reported.
"""
from __future__ import annotations

import csv
import logging
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ..classification.cropping import padded_crop
from ..classification.evaluate import classifier_probs, eval_classifier_crops
from ..classification.train_classifier import best_weights as classifier_weights
from ..common import cap_threads, fmt_dur, path, write_json_atomic
from ..common.boxes import read_yolo_labels
from ..common.notify import Notifier, kv_table
from ..detection.evaluate import evaluate_detector, match_predictions
from ..detection.train_detector import best_weights as detector_weights
from .calibration import calibrate, pr_grid

LOG = logging.getLogger("pothole.eval")


# ============================================================================ two-stage evaluation
def collect_candidates(det_model, cls_model, ds: Path, items: list[dict], cfg: dict) -> tuple[dict, int]:
    c, cal = cfg["crops"], cfg["calibrate"]
    imgsz = int(cfg["detector"]["imgsz"])
    det_l, cls_l, tp_l, gid_l = [], [], [], []
    total_gt, gt_offset = 0, 0
    for n, m in enumerate(items, 1):
        W, H = int(m["w"]), int(m["h"])
        gt = read_yolo_labels(ds / "labels" / m["split"] / (m["uid"] + ".txt"), W, H) \
            if m["use"] == "positive" else np.zeros((0, 4))
        total_gt += len(gt)
        r = det_model.predict(str(ds / m["image"]), conf=float(cal["det_conf_min"]), imgsz=imgsz, device="cpu",
                              verbose=False)[0]
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            tp, gid = match_predictions(xyxy, conf, gt, float(cal["iou_match"]))
            with Image.open(ds / m["image"]) as im:
                im = im.convert("RGB")
                crops = [padded_crop(im, b, float(c["pad_ratio"])) for b in xyxy]
            cls_l += classifier_probs(cls_model, crops, imgsz=int(cfg["classifier"]["imgsz"])).tolist()
            det_l += conf.tolist()
            tp_l += tp.tolist()
            gid_l += [g + gt_offset if g >= 0 else -1 for g in gid.tolist()]
        gt_offset += len(gt)
        if n % 200 == 0:
            LOG.info("two-stage eval %d/%d", n, len(items))
    return {"det": det_l, "cls": cls_l, "tp": tp_l, "gid": gid_l}, total_gt


def run(cfg: dict, notifier: Notifier | None) -> dict:
    from ultralytics import YOLO

    t0 = time.time()
    cap_threads(cfg)
    ds = path(cfg, "dataset_dir")
    runs = path(cfg, "runs_dir")
    out = runs / "eval"
    out.mkdir(parents=True, exist_ok=True)
    det_w, cls_w = detector_weights(cfg), classifier_weights(cfg)
    det_model, cls_model = YOLO(str(det_w)), YOLO(str(cls_w))
    cal = cfg["calibrate"]

    LOG.info("detector validation on test split")
    det_metrics = evaluate_detector(det_model, cfg, out)
    LOG.info("detector test: %s", det_metrics)

    cls_metrics = eval_classifier_crops(cls_model, path(cfg, "crops_dir") / "test",
                                        int(cfg["classifier"]["imgsz"]))
    LOG.info("classifier test crops: %s", cls_metrics)

    with open(ds / "manifest.csv", newline="") as f:
        man = [m for m in csv.DictReader(f) if m["split"] == "test"]
    if not cal.get("include_spare_negatives", True):
        man = [m for m in man if m["use"] != "spare"]
    cands, total_gt = collect_candidates(det_model, cls_model, ds, man, cfg)
    calib = calibrate(cands, total_gt, float(cal["target_precision"]), float(cal["max_recall_loss"]),
                      int(cal.get("min_accept_support", 20)))
    grid = pr_grid(cands, total_gt)
    result = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_images": len(man),
        "detector": det_metrics,
        "classifier": cls_metrics,
        "calibration": calib,
        "two_stage_grid": grid,
        "target_precision": float(cal["target_precision"]),
        "max_recall_loss": float(cal["max_recall_loss"]),
        "seconds": round(time.time() - t0),
    }
    write_json_atomic(out / "evaluation.json", result)
    write_json_atomic(out / "candidates.json", {"total_gt": total_gt, **cands})
    if notifier:
        rows = {**{f"det {k}": v for k, v in det_metrics.items()},
                **{f"cls {k}": v for k, v in cls_metrics.items()},
                "det auto_reject": calib["det"]["auto_reject"], "det auto_accept (alone)": calib["det"]["auto_accept"],
                "cls auto_accept": calib["cls"]["auto_accept"], "cls auto_reject": calib["cls"]["auto_reject"],
                **{f"automatic {k}": v for k, v in calib["combined"].items()},
                **{f"assisted {k}": v for k, v in calib["combined_assisted"].items() if "share" in k or "precision" in k},
                "time": fmt_dur(time.time() - t0)}
        t, h = kv_table(rows, "Evaluation + calibration (TEST split)")
        notifier.send("evaluation + calibration done", t, h)
    return {"evaluation": str(out / "evaluation.json"), "detector": det_metrics, "classifier": cls_metrics,
            "thresholds": {"det": calib["det"], "cls": calib["cls"]}}
