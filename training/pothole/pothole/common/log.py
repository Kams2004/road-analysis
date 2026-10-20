"""Logging setup (console + <log_dir>/pipeline.log) and an in-memory tail used in failure e-mails."""
from __future__ import annotations

import collections
import logging

from .config import path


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
    if getattr(root, "_pothole_setup", False):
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
    root._pothole_setup = True  # type: ignore[attr-defined]


def tail_lines(n: int = 40) -> str:
    return "\n".join(list(TAIL.lines)[-n:])
