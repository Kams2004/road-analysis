"""Orchestrator with a persistent state file: every stage is idempotent and resumable.

  python -m pothole.pipeline all                 run every stage that is not done (resumes after crash/reboot)
  python -m pothole.pipeline <stage>             run one stage (download, verify_convert, train_detector, build_crops,
                                                 train_classifier, train_severity, evaluate_calibrate, package)
  python -m pothole.pipeline status              show the state file
  python -m pothole.pipeline reset <stage> [--purge]   mark stage (and all later ones) pending; --purge deletes outputs
  python -m pothole.pipeline notify-test         send a test e-mail
  python -m pothole.pipeline smoke               synthetic ~20-image end-to-end run (1 epoch, imgsz 160)
Options: --config FILE, --set key.sub=value (repeatable), --no-mail, --skip-preflight
`all` and single stages first run a preflight (host RAM available / free disk) and abort with an e-mail if short.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Callable

from .common import DEFAULT_CONFIG, fmt_dur, load_config, now_iso, path, read_json, setup_logging, tail_lines
from .common.notify import Notifier, kv_table, load_env_file, make_notifier
from .common.preflight import preflight  # also imported by `./run.sh preflight`
from .common.state import Lock, StateFile

LOG = logging.getLogger("pothole.pipeline")


# Stage registry. Names and order are part of the on-disk contract (state file, ./run.sh <stage>, reset):
# never rename or reorder them - a running/resumed server depends on it (tests/test_compat.py).
STAGES = ["download", "verify_convert", "train_detector", "build_crops", "train_classifier", "train_severity",
          "evaluate_calibrate", "package"]


def _stage_fns() -> dict[str, Callable]:
    """stage name -> run(cfg, notifier). Each stage lives in the sub-package of the model it belongs to."""
    from .classification import build_crops, severity, train_classifier
    from .data import download, verify_convert
    from .detection import train_detector
    from .evaluation import evaluate_calibrate
    from .packaging import package

    return {
        "download": download.run,                      # data/
        "verify_convert": verify_convert.run,          # data/
        "train_detector": train_detector.run,          # detection/
        "build_crops": build_crops.run,                # classification/
        "train_classifier": train_classifier.run,      # classification/
        "train_severity": severity.run,                # classification/ (optional, config severity.enabled)
        "evaluate_calibrate": evaluate_calibrate.run,  # evaluation/
        "package": package.run,                        # packaging/
    }


def purge_targets(cfg: dict, stage: str) -> list[Path]:
    runs = path(cfg, "runs_dir")
    ds = path(cfg, "dataset_dir")
    return {
        "download": [],  # never deleted automatically (GBs); remove data/raw/<source> by hand
        "verify_convert": [ds, ds.parent / (ds.name + "_staging")],
        "train_detector": [runs / "detector"],
        "build_crops": [path(cfg, "crops_dir")],
        "train_classifier": [runs / "classifier"],
        "train_severity": [runs / "severity", path(cfg, "crops_dir").parent / "severity"],
        "evaluate_calibrate": [runs / "eval"],
        "package": [path(cfg, "models_dir") / ".last_package.json"],
    }[stage]


class State(StateFile):
    """The pipeline state file bound to STAGES (format: pothole.common.state)."""

    def __init__(self, p: Path):
        super().__init__(p, STAGES)


class Pipeline:
    def __init__(self, cfg: dict, notifier: Notifier | None, fns: dict[str, Callable] | None = None):
        self.cfg, self.n = cfg, notifier
        self.state = State(path(cfg, "state_file"))
        self.fns = fns or _stage_fns()

    def run_stage(self, s: str, force: bool = False) -> dict:
        st = self.state.get(s)
        if st["status"] == "done" and not force:
            LOG.info("stage %s already done - skipping", s)
            return st.get("info", {})
        if st["status"] == "running":
            LOG.warning("stage %s was interrupted (crash/reboot) - resuming", s)
        self.state.set(s, status="running", started=now_iso(), attempts=int(st.get("attempts", 0)) + 1, error=None)
        t0 = time.time()
        LOG.info("===== stage %s =====", s)
        try:
            info = self.fns[s](self.cfg, self.n) or {}
        except BaseException as e:
            interrupted = isinstance(e, KeyboardInterrupt)
            self.state.set(s, status="interrupted" if interrupted else "failed",
                           error=f"{type(e).__name__}: {str(e)[:1000]}", seconds=round(time.time() - t0))
            LOG.error("stage %s %s: %s", s, "interrupted" if interrupted else "FAILED", e)
            if not interrupted:
                LOG.debug(traceback.format_exc())
                if self.n:
                    t, h = kv_table({"stage": s, "error": f"{type(e).__name__}: {str(e)[:500]}",
                                     "attempt": self.state.get(s)["attempts"],
                                     "resume": "fix the cause, then ./run.sh all (finished stages are skipped)"},
                                    f"Stage {s} FAILED")
                    self.n.send(f"stage {s} FAILED", t + "\n\nLast log lines:\n" + tail_lines(40))
            raise
        self.state.set(s, status="done", finished=now_iso(), seconds=round(time.time() - t0),
                       info=json.loads(json.dumps(info, default=str)))
        LOG.info("stage %s done in %s", s, fmt_dur(time.time() - t0))
        return info

    def run_all(self) -> None:
        pending = [s for s in STAGES if self.state.get(s)["status"] != "done"]
        if not pending:
            LOG.info("all stages done - nothing to do (use reset to re-run)")
            return
        t0 = time.time()
        resumed = [s for s in pending if self.state.get(s).get("attempts", 0) > 0]
        if self.n:
            t, h = kv_table({"pending stages": ", ".join(pending), "resuming": ", ".join(resumed) or "-",
                             "work dir": self.cfg["paths"]["work_dir"]}, "Pipeline started")
            self.n.send("pipeline started" + (" (resume)" if resumed else ""), t, h)
        for s in pending:
            self.run_stage(s)
        if self.n:
            t, h = kv_table({"stages": ", ".join(pending), "time": fmt_dur(time.time() - t0)}, "Pipeline complete")
            self.n.send("pipeline complete", t, h)


# ============================================================================ smoke
def smoke_config(work: Path, base_cfg: dict) -> dict:
    from .data.synthetic import make_nienaber_source, make_yolo_source

    src = work / "synthetic_src"
    if not src.exists():
        make_yolo_source(src / "yolo", n=12)
        make_nienaber_source(src / "sa", n_pos=6, n_neg=4)
    cfg = json.loads(json.dumps(base_cfg))
    cfg["paths"]["work_dir"] = str(work)
    cfg["sources"] = {
        "synth_sa": {"enabled": True, "type": "local", "path": str(src / "sa"), "format": "nienaber",
                     "name": "synthetic SA-format", "license_note": "synthetic", "group_size": 1},
        "synth_yolo": {"enabled": True, "type": "local", "path": str(src / "yolo"), "format": "yolo_dirs",
                       "name": "synthetic YOLO", "license_note": "synthetic", "group_size": 1},
    }
    cfg["resources"].update(torch_threads=min(4, cfg["resources"].get("torch_threads", 4)), workers=0, io_workers=2)
    cfg["convert"].update(negative_fraction=0.2)
    cfg["detector"].update(epochs=1, imgsz=160, batch=4, patience=5, mosaic=0.0)
    cfg["classifier"].update(epochs=1, imgsz=96, batch=8, patience=5)
    cfg["crops"].update(hard_negative_conf=0.001)
    cfg["calibrate"].update(min_accept_support=1, det_conf_min=0.001)
    return cfg


def run_smoke(base_cfg: dict, notifier: Notifier | None, keep: bool) -> int:
    work = Path(os.environ.get("POTHOLE_SMOKE_DIR") or Path(base_cfg["paths"]["work_dir"]) / "smoke")
    if work.exists() and not keep:
        # keep cached base weights between smoke runs
        for sub in ("data", "runs", "models", "state", "synthetic_src"):
            shutil.rmtree(work / sub, ignore_errors=True)
    cfg = smoke_config(work, base_cfg)
    setup_logging(cfg)
    t0 = time.time()
    p = Pipeline(cfg, notifier)
    p.run_all()
    # predict on one test image with the packaged models
    from .inference.predict import main as predict_main

    pk = read_json(path(cfg, "models_dir") / ".last_package.json")
    img = next(iter(sorted((path(cfg, "dataset_dir") / "images" / "test").glob("*.jpg"))), None) \
        or next(iter(sorted((path(cfg, "dataset_dir") / "images" / "train").glob("*.jpg"))))
    predict_main([str(img), "--det", pk["files"]["detector"]["weights"], "--cls",
                  pk["files"]["classifier"]["weights"], "--out", str(work / "predictions")])
    card = read_json(Path(pk["files"]["detector"]["card"]))
    required = ["model_type", "name", "version", "created_at", "framework", "base", "classes", "imgsz", "datasets",
                "metrics", "thresholds", "sha256"]
    missing = [k for k in required if k not in card]
    print(f"\nSMOKE OK in {fmt_dur(time.time() - t0)} - models: {pk['files']} - card keys missing: {missing or 'none'}")
    return 0 if not missing else 1


# ============================================================================ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pothole.pipeline", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", help="all | status | reset | notify-test | smoke | <stage>")
    ap.add_argument("stage", nargs="?", help="stage name for reset")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--no-mail", action="store_true", help="do not send e-mails (log only)")
    ap.add_argument("--mail", action="store_true", help="smoke: send e-mails (default off for smoke)")
    ap.add_argument("--force", action="store_true", help="run a single stage even if marked done")
    ap.add_argument("--purge", action="store_true", help="reset: also delete the stage outputs")
    ap.add_argument("--keep", action="store_true", help="smoke: keep previous smoke outputs")
    ap.add_argument("--skip-preflight", action="store_true", help="do not check free RAM/disk before running")
    a = ap.parse_args(argv)

    def _sigterm(*_):  # docker stop -> clean "interrupted" state, resumable
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _sigterm)

    for envf in (os.environ.get("POTHOLE_ENV_FILE"), DEFAULT_CONFIG.parent / ".env"):
        if envf:
            load_env_file(envf)
    cfg = load_config(a.config, a.set)
    if os.environ.get("YOLO_CONFIG_DIR"):
        Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    cmd = a.command.replace("_", "-")

    if cmd == "notify-test":
        setup_logging(cfg)
        return make_notifier(cfg).test()
    if cmd == "status":
        st = State(path(cfg, "state_file"))
        for s in STAGES:
            d = st.get(s)
            print(f"{s:20s} {d['status']:12s} attempts={d.get('attempts', 0)} "
                  f"{('time=' + fmt_dur(d['seconds'])) if d.get('seconds') else ''} {d.get('error') or ''}")
        print(f"state file: {st.p}")
        return 0
    if cmd == "reset":
        if a.stage not in STAGES:
            ap.error(f"reset needs a stage: {', '.join(STAGES)}")
        st = State(path(cfg, "state_file"))
        with Lock(path(cfg, "state_file").with_suffix(".lock")):
            stages = st.reset_from(a.stage)
            if a.purge:
                for s in stages:
                    for t in purge_targets(cfg, s):
                        if t.is_dir():
                            shutil.rmtree(t)
                        elif t.exists():
                            t.unlink()
                        print(f"purged {t}")
        print(f"reset: {', '.join(stages)}")
        return 0
    if cmd == "smoke":
        notifier = make_notifier(cfg, dry_run=not a.mail)
        return run_smoke(cfg, notifier, a.keep)

    setup_logging(cfg)
    notifier = make_notifier(cfg, dry_run=a.no_mail)
    stage = a.command.replace("-", "_")
    if not a.skip_preflight:
        preflight(cfg, notifier)
    with Lock(path(cfg, "state_file").with_suffix(".lock")):
        p = Pipeline(cfg, notifier)
        try:
            if cmd == "all":
                p.run_all()
            elif stage in STAGES:
                p.run_stage(stage, force=a.force)
            else:
                ap.error(f"unknown command {a.command!r}")
        except KeyboardInterrupt:
            LOG.warning("interrupted - rerun to resume")
            return 130
        except Exception:  # noqa: BLE001
            LOG.error("pipeline stopped:\n%s", traceback.format_exc())
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
