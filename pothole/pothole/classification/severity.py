"""Optional stage train_severity - severity classifier (e.g. minor / moderate / severe) on a user-supplied
folder dataset (config.yaml `severity:`, disabled by default -> the stage is a no-op that records "disabled").

Outputs: <runs_dir>/severity/train/weights/best.pt, prepared data in <crops_dir>/../severity.
"""
from __future__ import annotations

import random
import shutil
from pathlib import Path

from ..common import IMG_EXTS, path
from ..common.notify import Notifier
from ..common.training import train_yolo
from .train_classifier import CLS_KEYS, classifier_train_args


def _prepare_severity(src: Path, out: Path, seed: int = 42) -> Path:
    """Accept either <src>/{train,val}/<class>/ or <src>/<class>/ (auto split 70/15/15)."""
    if (src / "train").is_dir() and ((src / "val").is_dir() or (src / "valid").is_dir()):
        if (src / "valid").is_dir() and not (src / "val").is_dir():
            out.mkdir(parents=True, exist_ok=True)
            for s, d in (("train", "train"), ("valid", "val"), ("test", "test")):
                if (src / s).is_dir() and not (out / d).exists():
                    (out / d).symlink_to((src / s).resolve())
            return out
        return src
    classes = sorted(d for d in src.iterdir() if d.is_dir())
    if len(classes) < 2:
        raise ValueError(f"severity dataset {src} needs >= 2 class folders (e.g. minor/ moderate/ severe/)")
    rng = random.Random(seed)
    for cdir in classes:
        imgs = sorted(p for p in cdir.rglob("*") if p.suffix.lower() in IMG_EXTS)
        rng.shuffle(imgs)
        n = len(imgs)
        cut = {"train": (0, int(0.7 * n)), "val": (int(0.7 * n), int(0.85 * n)), "test": (int(0.85 * n), n)}
        for s, (a, b) in cut.items():
            dd = out / s / cdir.name
            dd.mkdir(parents=True, exist_ok=True)
            for p in imgs[a:b]:
                if not (dd / p.name).exists():
                    shutil.copy2(p, dd / p.name)
    return out


def run(cfg: dict, notifier: Notifier | None) -> dict:
    s = cfg.get("severity", {})
    if not s.get("enabled"):
        return {"status": "disabled"}
    src = Path(s.get("path") or "")
    if not src.is_absolute():
        src = Path(cfg["paths"]["work_dir"]) / src
    if not src.is_dir():
        raise FileNotFoundError(f"severity.path {src} not found")
    data = _prepare_severity(src, path(cfg, "crops_dir").parent / "severity")
    return train_yolo(cfg, notifier, title="severity classifier", base=s.get("base", "yolov8n-cls.pt"),
                      data=str(data), run_root=path(cfg, "runs_dir") / "severity",
                      train_args=classifier_train_args(cfg, {**cfg["classifier"], **s}), keys=CLS_KEYS)
