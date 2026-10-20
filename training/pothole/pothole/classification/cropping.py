"""Classifier crop geometry, shared by build_crops, evaluate_calibrate and predict.

MUST match the backend (backend/app/services/model_registry.crop_box): padding = round(ratio * box_w) horizontally and
round(ratio * box_h) vertically around the integer box, clipped to the image, NOT squared, NOT resized - the
classifier receives the raw crop and ultralytics' classify transform resizes it to `imgsz`.
The ratio is written into the classifier card as `crop_pad_ratio` so the API cuts identical crops.
"""
from __future__ import annotations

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
