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


def ls_to_yolo(v: dict) -> tuple[float, float, float, float]:
    """Label Studio value (percent, top-left, rotation 0) -> clipped YOLO (cx, cy, w, h) in [0, 1]."""
    if abs(float(v.get("rotation", 0) or 0)) > 0.5:
        raise ValueError("rotated rectangles are not supported")
    x0 = max(0.0, float(v["x"]) / 100.0)
    y0 = max(0.0, float(v["y"]) / 100.0)
    x1 = min(1.0, (float(v["x"]) + float(v["width"])) / 100.0)
    y1 = min(1.0, (float(v["y"]) + float(v["height"])) / 100.0)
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
