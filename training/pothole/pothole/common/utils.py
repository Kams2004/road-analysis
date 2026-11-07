"""Small shared helpers: atomic JSON, CPU thread caps, formatting, base-weight download, file-type constants."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from .config import path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


def write_json_atomic(p: Path, data: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def read_json(p: Path, default: Any = None) -> Any:
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def device_for(cfg: dict | None = None):
    """Torch device for training / inference: `resources.device` (`auto` default, `cpu`, `0`, `0,1`…);
    `auto` = the first CUDA GPU when one is usable, else the CPU (the server has none: unchanged there)."""
    want = str(((cfg or {}).get("resources") or {}).get("device", "auto")).strip().lower()
    if want != "auto":
        return int(want) if want.isdigit() else want
    try:
        import torch

        return 0 if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover - torch missing in pure unit tests
        return "cpu"


def cap_threads(cfg: dict) -> int:
    """Cap torch / ultralytics CPU threads (ultralytics resets them to min(8, cpu_count-1))."""
    n = int(cfg.get("resources", {}).get("torch_threads", 6))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_MAX_THREADS"):
        os.environ[var] = str(n)
    try:
        import torch

        torch.set_num_threads(n)
        import ultralytics.utils as uu
        import ultralytics.utils.torch_utils as ut

        uu.NUM_THREADS = n
        ut.NUM_THREADS = n
    except ImportError:  # pragma: no cover - torch missing in pure unit tests
        pass
    try:
        import cv2

        cv2.setNumThreads(min(n, 2))
    except ImportError:  # pragma: no cover
        pass
    return n


def fmt_dur(seconds: float | None) -> str:
    if seconds is None or seconds != seconds or seconds < 0:
        return "?"
    s = int(seconds)
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    if d:
        return f"{d}d {h}h {m}m"
    if h:
        return f"{h}h {m}m"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} TB"


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def ensure_weights(cfg: dict, name: str) -> str:
    """Return a local path to base weights `name`, downloading into weights_dir once."""
    wdir = path(cfg, "weights_dir")
    wdir.mkdir(parents=True, exist_ok=True)
    local = wdir / name
    if local.exists() and local.stat().st_size > 0:
        return str(local)
    from ultralytics.utils.downloads import attempt_download_asset

    got = attempt_download_asset(str(local))
    return str(got)
