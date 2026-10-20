"""Persistent pipeline state (JSON) + an exclusive lock so two runs never share a work dir."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path

from .core import now_iso, read_json, write_json_atomic

STAGES = ["download", "verify_convert", "train_detector", "build_crops", "train_classifier",
          "evaluate_calibrate", "package"]


class State:
    """JSON state file: {"stages": {name: {status, attempts, started, finished, seconds, info, error}}}"""

    def __init__(self, p: Path, stages: list[str] | None = None):
        self.p = p
        self.stages = stages or STAGES
        self.data = read_json(p, None) or {"created": now_iso(), "stages": {}}
        for s in self.stages:
            self.data["stages"].setdefault(s, {"status": "pending", "attempts": 0})

    def save(self) -> None:
        self.data["updated"] = now_iso()
        write_json_atomic(self.p, self.data)

    def get(self, s: str) -> dict:
        return self.data["stages"][s]

    def set(self, s: str, **kw) -> None:
        self.data["stages"][s].update(kw)
        self.save()

    def reset_from(self, stage: str) -> list[str]:
        idx = self.stages.index(stage)
        for s in self.stages[idx:]:
            self.data["stages"][s] = {"status": "pending", "attempts": 0}
        self.save()
        return self.stages[idx:]


class Lock:
    def __init__(self, p: Path):
        self.p = p
        self.f = None

    def __enter__(self):
        self.p.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.p, "w")
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another pipeline run holds {self.p} - is a container already running?") from None
        self.f.write(str(os.getpid()))
        self.f.flush()
        return self

    def __exit__(self, *a):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()
