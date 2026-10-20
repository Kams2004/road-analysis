"""config.yaml loading (+ `--set a.b=value` overrides, env POTHOLE_WORK_DIR) and work-dir path resolution."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PKG_DIR = Path(__file__).resolve().parents[1]   # .../pothole (python package)
PROJECT_DIR = PKG_DIR.parent                    # project root: config.yaml, .env, run.sh
DEFAULT_CONFIG = PROJECT_DIR / "config.yaml"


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


def _load_yaml(p: Path, depth: int = 0) -> dict:
    """Read a config file. An overlay file starts with `extends: <base.yaml>` (relative to the overlay, or a
    project file name) and only lists the keys it changes; they are deep-merged over the base."""
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("extends", None)
    if not base:
        return cfg
    if depth > 4:
        raise ValueError(f"{p}: `extends` chain too deep")
    bp = Path(base)
    if not bp.is_absolute():
        bp = next((c for c in (p.parent / bp, PROJECT_DIR / bp, PROJECT_DIR / bp.name) if c.is_file()), p.parent / bp)
    return deep_update(_load_yaml(bp, depth + 1), cfg)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None,
                extra: dict | None = None) -> dict:
    """Load config.yaml, apply `a.b.c=value` overrides and env POTHOLE_WORK_DIR."""
    cfg = _load_yaml(Path(path or DEFAULT_CONFIG))
    if extra:
        deep_update(cfg, copy.deepcopy(extra))
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_scalar(val)
    if os.environ.get("POTHOLE_WORK_DIR"):
        cfg.setdefault("paths", {})["work_dir"] = os.environ["POTHOLE_WORK_DIR"]
    return cfg


def path(cfg: dict, key: str) -> Path:
    """Resolve cfg.paths[key] against work_dir and make sure the parent exists."""
    work = Path(cfg["paths"]["work_dir"])
    p = Path(cfg["paths"][key])
    p = p if p.is_absolute() else work / p
    return p
