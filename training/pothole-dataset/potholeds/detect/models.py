"""Old detector + crop classifier v1 (container side: needs ultralytics / torch / cv2)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .rules import KEPT, Rules, crop_box, decide, geometry_reason


def load_card(weights: str | Path) -> dict:
    p = Path(str(weights)[:-3] + ".json")
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


class PotholeModels:
    def __init__(self, det: str | Path, cls: str | Path, *, det_imgsz: int = 0, conf: float = 0.25,
                 rules: Rules | None = None):
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
        self.det_path, self.cls_path = str(det), str(cls)
        self.det_card, self.cls_card = load_card(det), load_card(cls)
        self.det = YOLO(self.det_path)
        self.cls = YOLO(self.cls_path)
        self.det_imgsz = int(det_imgsz or self.det_card.get("imgsz", 640))
        self.cls_imgsz = int(self.cls_card.get("imgsz", 224))
        self.pad = float(self.cls_card.get("crop_pad_ratio", 0.15))
        self.conf = conf
        self.rules = rules or Rules()
        thr = self.cls_card.get("thresholds", {}).get("auto_reject")
        if thr is not None and rules is None:
            self.rules.cls_reject = float(thr)
        self.p_index = list(self.cls.names.values()).index("pothole")
        self.version = (f"det={Path(self.det_path).parent.name}/{Path(self.det_path).name}@{self.det_imgsz}"
                        f"+cls={self.cls_card.get('version', '?')}")

    def analyze(self, frame) -> list[dict]:
        """All detector boxes with det conf, classifier P (only for boxes passing road/size rules) and the
        decision ('kept' or the failing rule)."""
        H, W = frame.shape[:2]
        r = self.det.predict(frame, imgsz=self.det_imgsz, conf=self.conf, verbose=False)[0]
        boxes = []
        for b in r.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
            boxes.append({"x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
                          "conf": round(float(b.conf), 4), "p": None})
        crops, idx = [], []
        for i, b in enumerate(boxes):
            if geometry_reason(b["x1"], b["y1"], b["x2"], b["y2"], W, H, self.rules) is None:
                cx1, cy1, cx2, cy2 = crop_box(b["x1"], b["y1"], b["x2"], b["y2"], W, H, self.pad)
                crop = frame[cy1:cy2, cx1:cx2]
                if crop.size:
                    crops.append(crop)
                    idx.append(i)
        if crops:
            for i, res in zip(idx, self.cls.predict(crops, imgsz=self.cls_imgsz, verbose=False)):
                boxes[i]["p"] = round(float(res.probs.data[self.p_index]), 4)
        for b in boxes:
            b["decision"] = decide(b["x1"], b["y1"], b["x2"], b["y2"], W, H, b["p"], self.rules)
        return boxes


def kept(boxes: list[dict]) -> list[dict]:
    return [b for b in boxes if b.get("decision") == KEPT]
