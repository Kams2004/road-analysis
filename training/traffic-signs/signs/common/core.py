"""Shared helpers: config, paths, logging, atomic JSON, thread caps, formatting."""
from __future__ import annotations

import collections
import copy
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import yaml

PKG_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = PKG_DIR.parent
DEFAULT_CONFIG = PROJECT_DIR / "config.yaml"

LOG = logging.getLogger("signs")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------- config
def _parse_scalar(v: str) -> Any:
    try:
        return yaml.safe_load(v)
    except yaml.YAMLError:
        return v


def deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path | None = None, overrides: list[str] | None = None,
                extra: dict | None = None) -> dict:
    """Load config.yaml, apply `a.b.c=value` overrides and env SIGNS_WORK_DIR."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if extra:
        deep_update(cfg, copy.deepcopy(extra))
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_scalar(val)
    if os.environ.get("SIGNS_WORK_DIR"):
        cfg.setdefault("paths", {})["work_dir"] = os.environ["SIGNS_WORK_DIR"]
    return cfg


def path(cfg: dict, key: str) -> Path:
    """Resolve cfg.paths[key] against work_dir and make sure the parent exists."""
    work = Path(cfg["paths"]["work_dir"])
    p = Path(cfg["paths"][key])
    p = p if p.is_absolute() else work / p
    return p


# ----------------------------------------------------------------------------- logging
class TailHandler(logging.Handler):
    """Keeps the last N formatted log lines in memory (for failure e-mails)."""

    def __init__(self, n: int = 200):
        super().__init__()
        self.lines: collections.deque[str] = collections.deque(maxlen=n)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.lines.append(self.format(record))
        except Exception:  # pragma: no cover
            pass


TAIL = TailHandler()


def setup_logging(cfg: dict | None = None, level: int = logging.INFO) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    if getattr(root, "_signs_setup", False):
        return
    root.setLevel(level)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(sh)
    TAIL.setFormatter(fmt)
    root.addHandler(TAIL)
    if cfg is not None:
        log_dir = path(cfg, "log_dir")
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    # ultralytics logs to its own non-propagating logger -> also capture its tail
    ul = logging.getLogger("ultralytics")
    ul.addHandler(TAIL)
    root._signs_setup = True  # type: ignore[attr-defined]


def tail_lines(n: int = 40) -> str:
    return "\n".join(list(TAIL.lines)[-n:])


# ----------------------------------------------------------------------------- misc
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
