"""Kit / repository / work-dir locations and file naming helpers (pure)."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parents[2]          # model-training/pothole-dataset
REPO_DIR = KIT_DIR.parents[1]                           # road-risk-analysis
IN_DOCKER = os.environ.get("POTHOLEDS_IN_DOCKER") == "1"


def host_path(p: str | Path) -> str:
    """Host path of a file mounted into the container (env POTHOLEDS_PATHMAP = JSON {container: host})."""
    import json

    try:
        m = json.loads(os.environ.get("POTHOLEDS_PATHMAP") or "{}")
    except ValueError:
        m = {}
    p = str(p)
    for c, h in sorted(m.items(), key=lambda kv: -len(kv[0])):
        if p == c or p.startswith(c.rstrip("/") + "/"):
            return h + p[len(c):]
    return p


def work_dir(arg: str | None = None) -> Path:
    p = Path(arg or os.environ.get("POTHOLEDS_WORK") or (KIT_DIR / "work"))
    p.mkdir(parents=True, exist_ok=True)
    return p.resolve()


def models_dir() -> Path:
    return Path(os.environ.get("POTHOLEDS_MODELS") or (REPO_DIR / "api" / "models"))


def default_det() -> Path:
    """OLD detector (official pipeline, no model card, imgsz 640)."""
    return models_dir() / "backup-before-v1" / "model_pothole.pt"


def default_cls() -> Path:
    """Crop classifier v1 (card model_pothole_classifier.json next to it)."""
    return models_dir() / "model_pothole_classifier.pt"


def slug(text: str, maxlen: int = 40) -> str:
    """Filesystem/URL-safe slug without double underscores (the '__' separator is reserved)."""
    s = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    s = re.sub(r"_+", "_", s)
    return s[:maxlen].strip("_") or "video"


def video_id(path: str | Path, size: int | None = None) -> str:
    """Stable id from the file name + size: two copies of the same file get the same id."""
    p = Path(path)
    if size is None:
        size = p.stat().st_size if p.exists() else 0
    h = hashlib.sha1(f"{p.name}|{size}".encode()).hexdigest()[:6]
    return f"{slug(p.stem)}-{h}"


def frame_stem(vid: str, kind: str, seg: int, t: float) -> str:
    """'<video>__z003__t00123500' (zone frame) or '<video>__n002__t...' (clean-road negative).
    Everything before the second '__' is the leakage group (video + zone)."""
    if kind not in ("z", "n"):
        raise ValueError(kind)
    return f"{vid}__{kind}{int(seg):03d}__t{int(round(t * 1000)):08d}"


STEM_RE = re.compile(r"^(?P<group>(?P<video>[A-Za-z0-9_-]+?)__(?P<kind>[zn])(?P<seg>\d+))__t(?P<ms>\d+)$")


def parse_stem(stem: str) -> dict | None:
    m = STEM_RE.match(stem)
    if not m:
        return None
    d = m.groupdict()
    return {"group": d["group"], "video": d["video"], "kind": d["kind"], "seg": int(d["seg"]),
            "t": int(d["ms"]) / 1000.0}


def fmt_t(t: float | None) -> str:
    if t is None:
        return "-"
    t = int(round(t))
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"
