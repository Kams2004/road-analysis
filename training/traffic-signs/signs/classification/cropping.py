"""Crop geometry shared by build_crops, evaluate_calibrate and predict.

MUST match the backend crop rule (backend/app/services/model_registry.crop_box, crop_pad_ratio branch): padding = round(ratio * box_w) horizontally and
round(ratio * box_h) vertically around the integer box, clipped to the image, NOT squared, NOT resized - the
classifier receives the raw crop and ultralytics' classify transform resizes it to `imgsz`.
The ratio is written into the classifier card as `crop_pad_ratio` so the API cuts identical crops.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def crop_box(x1: float, y1: float, x2: float, y2: float, width: int, height: int,
             pad_ratio: float) -> tuple[int, int, int, int]:
    """Same arithmetic as the backend's crop_box (card crop_pad_ratio branch)."""
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    px = int(round(pad_ratio * (x2 - x1)))
    py = int(round(pad_ratio * (y2 - y1)))
    return max(0, x1 - px), max(0, y1 - py), min(width, x2 + px), min(height, y2 + py)


def padded_crop(img: Image.Image, xyxy, pad_ratio: float = 0.15, max_side: int | None = None) -> Image.Image:
    """Crop exactly like the API. `max_side` only shrinks very large crops for storage (aspect kept)."""
    W, H = img.size
    box = crop_box(*xyxy[:4], W, H, pad_ratio)
    if box[2] - box[0] < 1 or box[3] - box[1] < 1:
        box = (0, 0, min(W, 1), min(H, 1))
    crop = img.crop(box)
    if max_side and max(crop.size) > max_side:
        s = max_side / max(crop.size)
        crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.BILINEAR)
    return crop


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between boxes a (N,4) and b (M,4) in xyxy."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def read_yolo_labels(p, W: int, H: int) -> np.ndarray:
    """YOLO txt -> (N,4) xyxy pixels."""
    out = []
    try:
        for ln in open(p, encoding="utf-8").read().splitlines():
            t = ln.split()
            if len(t) >= 5:
                cx, cy, w, h = (float(v) for v in t[1:5])
                out.append(((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    except FileNotFoundError:
        pass
    return np.array(out, dtype=float).reshape(-1, 4)


def read_yolo_labels_cls(p, W: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    """YOLO txt -> ((N,4) xyxy pixels, (N,) class ids)."""
    boxes, cls = [], []
    try:
        for ln in open(p, encoding="utf-8").read().splitlines():
            t = ln.split()
            if len(t) >= 5:
                cx, cy, w, h = (float(v) for v in t[1:5])
                boxes.append(((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
                cls.append(int(float(t[0])))
    except FileNotFoundError:
        pass
    return np.array(boxes, dtype=float).reshape(-1, 4), np.array(cls, dtype=int)


def ioa(pred: np.ndarray, objs: np.ndarray) -> np.ndarray:
    """Intersection over the PREDICTED box area, (N,M): share of each prediction lying inside each object box."""
    pred = np.asarray(pred, dtype=float).reshape(-1, 4)
    objs = np.asarray(objs, dtype=float).reshape(-1, 4)
    if not len(pred) or not len(objs):
        return np.zeros((len(pred), len(objs)))
    ix0 = np.maximum(pred[:, None, 0], objs[None, :, 0])
    iy0 = np.maximum(pred[:, None, 1], objs[None, :, 1])
    ix1 = np.minimum(pred[:, None, 2], objs[None, :, 2])
    iy1 = np.minimum(pred[:, None, 3], objs[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    return inter / np.maximum(area[:, None], 1e-9)


def attribute_category(box, objects: list[tuple[str, tuple]], min_ioa: float) -> str:
    """Name of the negative object (person, plate, tree, ...) that contains most of `box`, else 'other'."""
    if not objects:
        return "other"
    m = ioa(np.array([box[:4]]), np.array([o[1] for o in objects]))[0]
    j = int(np.argmax(m))
    return objects[j][0] if m[j] >= min_ioa else "other"
