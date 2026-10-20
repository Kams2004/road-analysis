"""Shared infrastructure used by every stage (no model-specific code here).

  config.py     config.yaml loading, --set overrides, work-dir path resolution (`path(cfg, "runs_dir")`)
  log.py        logging setup + in-memory log tail for failure e-mails
  utils.py      atomic JSON, CPU thread caps, formatting, base-weight download
  state.py      pipeline state file (work/state/pipeline_state.json) + single-run lock
  preflight.py  host RAM / disk / load check before a run
  notify.py     e-mail notifications (Gmail SMTP, optional Graph fallback)
  training.py   generic resumable ultralytics training runner + progress e-mails (used by detection AND
                classification; model-specific arguments live in those packages)
  boxes.py      box geometry shared by detection and classification (IoU, YOLO label reading)

The most used helpers are re-exported here: `from pothole.common import load_config, path`.
"""
from .config import DEFAULT_CONFIG, PKG_DIR, PROJECT_DIR, deep_update, load_config, path
from .log import TAIL, setup_logging, tail_lines
from .utils import (IMG_EXTS, SPLITS, cap_threads, ensure_weights, fmt_bytes, fmt_dur, now_iso, read_json,
                    write_json_atomic)

__all__ = ["DEFAULT_CONFIG", "PKG_DIR", "PROJECT_DIR", "deep_update", "load_config", "path", "TAIL",
           "setup_logging", "tail_lines", "IMG_EXTS", "SPLITS", "cap_threads", "ensure_weights", "fmt_bytes",
           "fmt_dur", "now_iso", "read_json", "write_json_atomic"]
