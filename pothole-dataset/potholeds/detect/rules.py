"""Box filtering rules of the official pothole pipeline (pure).

Order: road rule -> size rules -> classifier probability. A box is *kept* when it passes all of them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

KEPT = "kept"


@dataclass
class Rules:
    road_ymin: float = 0.45       # box centre y must be >= road_ymin * H (below the horizon / OSD)
    max_w: float = 0.40           # box width <= max_w * W
    max_area: float = 0.12        # box area <= max_area * W * H
    edge_px: float = 2.0          # a box "touches" an edge when it is within edge_px of it
    edge_max_w: float = 0.25      # edge-touching boxes wider than this (fraction of W) are dropped
    cls_reject: float = 0.0738    # classifier card thresholds.auto_reject (P <= this -> rejected, like the API)

    def to_dict(self) -> dict:
        return asdict(self)


def geometry_reason(x1: float, y1: float, x2: float, y2: float, W: int, H: int, r: Rules) -> str | None:
    """None when the box passes the road + size rules, else the reason."""
    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
    if w <= 0 or h <= 0:
        return "empty"
    if (y1 + y2) / 2 < r.road_ymin * H:
        return "off_road"
    if w > r.max_w * W:
        return "too_wide"
    if w * h > r.max_area * W * H:
        return "too_big"
    touches = x1 <= r.edge_px or y1 <= r.edge_px or x2 >= W - r.edge_px or y2 >= H - r.edge_px
    if touches and w > r.edge_max_w * W:
        return "edge_wide"
    return None


def decide(x1, y1, x2, y2, W, H, p: float | None, r: Rules) -> str:
    """'kept' or the first failing rule ('off_road', 'too_wide', 'too_big', 'edge_wide', 'low_p')."""
    g = geometry_reason(x1, y1, x2, y2, W, H, r)
    if g:
        return g
    if p is None or p <= r.cls_reject:
        return "low_p"
    return KEPT


def crop_box(x1, y1, x2, y2, W, H, pad_ratio: float = 0.15) -> tuple[int, int, int, int]:
    """Padded crop exactly like the API / training (pad = ratio * box w/h per side, clipped, not squared)."""
    pw, ph = int((x2 - x1) * pad_ratio), int((y2 - y1) * pad_ratio)
    return max(0, int(x1) - pw), max(0, int(y1) - ph), min(W, int(x2) + pw), min(H, int(y2) + ph)
