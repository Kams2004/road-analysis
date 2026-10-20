"""Detector evaluation on the TEST split: mAP / P / R overall and per class (ultralytics val), and the
false-positive breakdown by negative object category (person, motorcycle, plate, tree, ...)."""
from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

LOG = logging.getLogger("signs.det_eval")


def validate_test(det_model, ds: Path, cfg: dict, out: Path, names: list[str]) -> dict:
    v = det_model.val(data=str(ds / "data.yaml"), split="test", imgsz=int(cfg["detector"]["imgsz"]),
                      batch=int(cfg["detector"]["batch"]), device="cpu", workers=int(cfg["resources"]["workers"]),
                      project=str(out), name="detector_test", exist_ok=True, plots=True, verbose=False)
    b = v.box
    res = {"mAP50": round(float(b.map50), 4), "mAP50_95": round(float(b.map), 4),
           "precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4), "per_class": {}}
    idx = [int(i) for i in np.asarray(getattr(b, "ap_class_index", []), dtype=int).reshape(-1)]
    for j, ci in enumerate(idx):
        n = names[int(ci)] if int(ci) < len(names) else str(ci)
        res["per_class"][n] = {"mAP50": round(float(b.ap50[j]), 4), "mAP50_95": round(float(b.ap[j]), 4),
                               "precision": round(float(b.p[j]), 4), "recall": round(float(b.r[j]), 4)}
    for n in names:
        res["per_class"].setdefault(n, {"mAP50": None, "note": "no test boxes"})
    return res


def fp_by_category(cands: dict, decisions: dict[str, np.ndarray] | None, det_reject: dict[str, float]) -> dict:
    """Count detector false positives per attributed category.
    cands: arrays det_cls (names), det (conf), tp, fp_cat. decisions: {mode: array of decisions}.
    detector_fp counts FPs that survive the detector's per-class auto_reject; after_classifier counts those not
    auto-rejected by the two-stage policy (automatic mode); auto_accepted those wrongly auto-accepted."""
    out: dict = defaultdict(lambda: {"detector_fp": 0, "after_classifier": 0, "auto_accepted": 0})
    det_cls = np.asarray(cands["det_cls"], dtype=object)
    conf = np.asarray(cands["det"], float)
    tp = np.asarray(cands["tp"], bool)
    cat = np.asarray(cands["fp_cat"], dtype=object)
    dec = None if decisions is None else np.asarray(decisions.get("automatic"), dtype=object)
    for i in np.where(~tp)[0]:
        if conf[i] < float(det_reject.get(det_cls[i], 0.0)):
            continue
        d = out[cat[i] or "other"]
        d["detector_fp"] += 1
        if dec is not None and len(dec):
            d["after_classifier"] += int(dec[i] != "auto_reject")
            d["auto_accepted"] += int(dec[i] == "auto_accept")
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["detector_fp"]))
