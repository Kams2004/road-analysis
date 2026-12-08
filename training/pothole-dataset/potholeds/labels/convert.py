"""Box coordinate conversions between pixels, YOLO (normalised centre) and Label Studio (percent top-left)."""
from __future__ import annotations

import secrets


def xyxy_to_yolo(x1, y1, x2, y2, W, H) -> tuple[float, float, float, float]:
    x1, x2 = max(0.0, min(x1, x2)), min(float(W), max(x1, x2))
    y1, y2 = max(0.0, min(y1, y2)), min(float(H), max(y1, y2))
    return ((x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H)


def yolo_to_xyxy(cx, cy, w, h, W, H) -> tuple[float, float, float, float]:
    return ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)


def yolo_to_ls(cx, cy, w, h) -> dict:
    """Label Studio rectangle value: x, y = top-left corner, all in percent of the image."""
    return {"x": (cx - w / 2) * 100.0, "y": (cy - h / 2) * 100.0, "width": w * 100.0, "height": h * 100.0,
            "rotation": 0}


def ls_to_yolo(v: dict, img_w: float = 0, img_h: float = 0) -> tuple[float, float, float, float]:
    """Label Studio value (percent, top-left) -> clipped YOLO (cx, cy, w, h) in [0, 1]. A rotated rectangle
    (Label Studio turns it clockwise around its top-left corner) becomes the upright box that encloses it;
    that needs the image size (`original_width` / `original_height` of the result) - ValueError without it."""
    x, y, w, h = (float(v[k]) for k in ("x", "y", "width", "height"))
    rot = float(v.get("rotation", 0) or 0)
    if abs(rot) > 0.5:
        if img_w <= 0 or img_h <= 0:
            raise ValueError("rotated rectangle without the image size")
        import math
        c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        pw, ph = w * img_w / 100.0, h * img_h / 100.0
        xs, ys = [], []
        for dx, dy in ((0, 0), (pw, 0), (0, ph), (pw, ph)):
            xs.append(x + (dx * c - dy * s) * 100.0 / img_w)
            ys.append(y + (dx * s + dy * c) * 100.0 / img_h)
        x, y, w, h = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
    x0, y0 = max(0.0, x / 100.0), max(0.0, y / 100.0)
    x1, y1 = min(1.0, (x + w) / 100.0), min(1.0, (y + h) / 100.0)
    return ((x0 + x1) / 2, (y0 + y1) / 2, max(0.0, x1 - x0), max(0.0, y1 - y0))


def yolo_line(cls: int, box: tuple) -> str:
    return f"{cls} " + " ".join(f"{v:.6f}" for v in box)


def parse_yolo_txt(text: str) -> list[tuple[int, float, float, float, float]]:
    out = []
    for ln in text.splitlines():
        t = ln.split()
        if len(t) < 5:
            continue
        try:
            out.append((int(float(t[0])), *(float(v) for v in t[1:5])))
        except ValueError:
            continue
    return out


def ls_prediction(boxes: list[dict], W: int, H: int, model_version: str, label: str = "pothole",
                  from_name: str = "label", to_name: str = "image") -> dict:
    """boxes: [{"x1","y1","x2","y2","conf","p"}] in pixels -> one Label Studio prediction."""
    res = []
    for b in boxes:
        v = yolo_to_ls(*xyxy_to_yolo(b["x1"], b["y1"], b["x2"], b["y2"], W, H))
        v = {k: round(x, 4) for k, x in v.items()}
        v["rectanglelabels"] = [label]
        res.append({"id": secrets.token_hex(5), "type": "rectanglelabels", "from_name": from_name,
                    "to_name": to_name, "original_width": int(W), "original_height": int(H), "image_rotation": 0,
                    "value": v, "score": round(float(b.get("p", 0.0)), 4),
                    "meta": {"text": [f"det_conf={b.get('conf', 0):.3f} P={b.get('p', 0):.3f}"]}})
    score = max((float(b.get("p", 0.0)) for b in boxes), default=0.0)
    return {"model_version": model_version, "score": round(score, 4), "result": res}
