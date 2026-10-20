"""Shared infrastructure: config, paths, logging, JSON helpers (core), e-mail (notify), state file + lock (state),
preflight checks (preflight), ultralytics training runner with progress mails (training)."""
from .core import *  # noqa: F401,F403
from .core import (DEFAULT_CONFIG, IMG_EXTS, LOG, PKG_DIR, PROJECT_DIR, SPLITS, TAIL, cap_threads,  # noqa: F401
                   deep_update, ensure_weights, fmt_bytes, fmt_dur, load_config, now_iso, path, read_json,
                   setup_logging, tail_lines, write_json_atomic)
