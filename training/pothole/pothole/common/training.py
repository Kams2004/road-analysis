"""Generic ultralytics training runner: resume-aware (<run_root>/train/weights/last.pt), CPU-capped, e-mail
progress callbacks. Model-agnostic: the detector (pothole.detection.train_detector) and the classifiers
(pothole.classification.train_classifier / severity) pass their own arguments and metric keys."""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

from .log import tail_lines
from .notify import Notifier, kv_table
from .utils import cap_threads, device_for, ensure_weights, fmt_dur, write_json_atomic

LOG = logging.getLogger("pothole.train")

class ProgressCallbacks:
    """Ultralytics callbacks -> mails at start, every `every_pct` % of epochs, at the end."""

    def __init__(self, notifier: Notifier | None, title: str, keys: dict[str, str], every_pct: int = 10):
        self.n, self.title, self.keys, self.every_pct = notifier, title, keys, max(1, int(every_pct))
        self.t0 = time.time()
        self.start_epoch = 0
        self.last_bucket = -1
        self.best: dict = {}

    def _metrics(self, trainer) -> dict:
        m = trainer.metrics or {}
        return {k: round(float(m[v]), 4) for k, v in self.keys.items() if v in m}

    def on_train_start(self, trainer):
        self.t0 = time.time()
        self.start_epoch = int(getattr(trainer, "start_epoch", 0) or 0)
        self.last_bucket = int(100 * self.start_epoch / max(1, trainer.epochs)) // self.every_pct
        if self.n:
            a = trainer.args
            t, h = kv_table({"run dir": trainer.save_dir, "epochs": trainer.epochs,
                             "resumed from epoch": self.start_epoch if self.start_epoch else "-",
                             "imgsz": a.imgsz, "batch": a.batch, "workers": a.workers, "device": a.device,
                             "train images": len(getattr(trainer.train_loader, "dataset", []) or []),
                             }, f"{self.title}: training started")
            self.n.send(f"{self.title} started", t, h)

    def on_fit_epoch_end(self, trainer):
        ep = int(trainer.epoch) + 1
        total = int(trainer.epochs)
        pct = 100 * ep / max(1, total)
        bucket = int(pct) // self.every_pct
        metrics = self._metrics(trainer)
        fit = float(getattr(trainer, "best_fitness", 0) or 0)
        self.best = {"best_fitness": round(fit, 4), **metrics}
        if bucket <= self.last_bucket or ep >= total:
            return
        self.last_bucket = bucket
        el = time.time() - self.t0
        done = ep - self.start_epoch
        eta = el / done * (total - ep) if done > 0 else None
        LOG.info("%s epoch %d/%d %s ETA %s", self.title, ep, total, metrics, fmt_dur(eta))
        if self.n:
            rows = {"epoch": f"{ep}/{total} ({pct:.0f} %)", **metrics,
                    "best fitness": round(fit, 4), "elapsed (this session)": fmt_dur(el),
                    "time / epoch": fmt_dur(el / done if done else None), "ETA (max epochs)": fmt_dur(eta)}
            t, h = kv_table(rows, f"{self.title}: {pct:.0f} %")
            self.n.send(f"{self.title} {pct:.0f}% (epoch {ep}/{total})", t, h)

    def on_train_end(self, trainer):
        if not self.n:
            return
        stopper = getattr(trainer, "stopper", None)
        early = bool(getattr(stopper, "possible_stop", False)) or (int(trainer.epoch) + 1 < int(trainer.epochs))
        rows = {"epochs run": int(trainer.epoch) + 1, "early stop": early, **self._metrics(trainer),
                "best weights": str(trainer.best), "elapsed (this session)": fmt_dur(time.time() - self.t0)}
        t, h = kv_table(rows, f"{self.title}: training finished")
        self.n.send(f"{self.title} finished", t, h)

    def register(self, model) -> None:
        model.add_callback("on_train_start", self.on_train_start)
        model.add_callback("on_fit_epoch_end", self.on_fit_epoch_end)
        model.add_callback("on_train_end", self.on_train_end)


def _ckpt_epoch(p: Path) -> int:
    """Epoch stored in an ultralytics checkpoint; -1 when training finished (optimizer stripped)."""
    import torch

    try:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        return int(ck.get("epoch", -1)) if ck.get("optimizer") is not None else -1
    except Exception as e:  # noqa: BLE001
        LOG.warning("cannot read %s (%s) - treating as not resumable", p, e)
        return -2


def pin_ultralytics_dirs(cfg: dict) -> None:
    """Point ultralytics' default runs/weights dirs into the work dir (only when YOLO_CONFIG_DIR is ours,
    so a developer's global ultralytics settings are never rewritten)."""
    import os

    if not os.environ.get("YOLO_CONFIG_DIR"):
        return
    from ultralytics.utils import SETTINGS

    from .config import path

    want = {"runs_dir": str(path(cfg, "runs_dir")), "weights_dir": str(path(cfg, "weights_dir"))}
    if any(SETTINGS.get(k) != v for k, v in want.items()):
        SETTINGS.update(want)


def train_yolo(cfg: dict, notifier: Notifier | None, *, title: str, base: str, data: str, run_root: Path,
               train_args: dict, keys: dict[str, str]) -> dict:
    """Train (or resume) an ultralytics model in <run_root>/train. Idempotent via a '.done' marker."""
    from ultralytics import YOLO

    cap_threads(cfg)
    pin_ultralytics_dirs(cfg)
    run_dir = run_root / "train"
    best, last, done = run_dir / "weights" / "best.pt", run_dir / "weights" / "last.pt", run_dir / ".done"
    if done.exists() and best.exists():
        LOG.info("%s already trained: %s", title, best)
        return {"best": str(best), "status": "cached"}
    cb = ProgressCallbacks(notifier, title, keys, cfg.get("notify", {}).get("progress_every_pct", 10))
    t0 = time.time()
    try:
        ep = _ckpt_epoch(last) if last.exists() else -2
        if last.exists() and ep == -1 and best.exists():
            # finished (optimizer stripped) but the .done marker was not written (crash right at the end)
            LOG.info("%s: %s is a finished checkpoint - nothing to resume", title, last)
        elif last.exists() and ep >= 0:
            LOG.info("resuming %s from %s (epoch %d)", title, last, ep + 1)
            model = YOLO(str(last))
            cb.register(model)
            model.train(resume=True)
        else:
            if last.exists():
                LOG.warning("%s: unusable checkpoint %s - starting a fresh training", title, last)
                shutil.rmtree(run_dir, ignore_errors=True)
            model = YOLO(ensure_weights(cfg, base))
            cb.register(model)
            model.train(data=data, project=str(run_root), name="train", exist_ok=True, device=device_for(cfg), **train_args)
    except BaseException as e:
        if notifier and not isinstance(e, KeyboardInterrupt):
            t, h = kv_table({"error": f"{type(e).__name__}: {str(e)[:500]}", "run dir": str(run_dir),
                             "resume": "rerun ./run.sh all (resumes from last.pt)"}, f"{title}: FAILED")
            notifier.send(f"{title} FAILED", t + "\n\nLast log lines:\n" + tail_lines(40))
        raise
    if not best.exists():
        raise RuntimeError(f"{title}: training ended without {best}")
    done.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    info = {"best": str(best), "status": "trained", "seconds": round(time.time() - t0), "final": cb.best}
    write_json_atomic(run_dir / "pipeline_info.json", info)
    return info
