"""Orchestrator with a persistent state file: every stage is idempotent and resumable.

  python -m signs.pipeline all                 run every stage that is not done (resumes after crash/reboot)
  python -m signs.pipeline <stage>             one stage: download, verify_convert, train_detector, build_crops,
                                               train_classifier, evaluate_calibrate, package
  python -m signs.pipeline status              show the state file
  python -m signs.pipeline reset <stage> [--purge]   mark stage (and all later ones) pending; --purge deletes outputs
  python -m signs.pipeline notify-test         send a test e-mail
  python -m signs.pipeline preflight           RAM / disk / "pothole training still running?" check only
  python -m signs.pipeline smoke               synthetic end-to-end run (local HTTP server, 1 epoch each)
Options: --config FILE, --set key.sub=value (repeatable), --no-mail, --skip-preflight, --force-concurrent
`all` and single stages first run a preflight and abort with an e-mail if RAM/disk is short or if the container
viasafe-pothole-train is still running (unless --force-concurrent).
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import logging
import os
import shutil
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Callable

from .common import DEFAULT_CONFIG, fmt_dur, load_config, now_iso, path, read_json, setup_logging, tail_lines
from .common.notify import Notifier, kv_table, load_env_file, make_notifier
from .common.preflight import preflight
from .common.state import STAGES, Lock, State

LOG = logging.getLogger("signs.pipeline")


def _stage_fns() -> dict[str, Callable]:
    from .classification import build_crops, train_classifier
    from .data import download, verify_convert
    from .detection import train_detector
    from .evaluation import calibrate
    from .packaging import package

    return {
        "download": download.run,
        "verify_convert": verify_convert.run,
        "train_detector": train_detector.run,
        "build_crops": build_crops.run,
        "train_classifier": train_classifier.run,
        "evaluate_calibrate": calibrate.run,
        "package": package.run,
    }


def purge_targets(cfg: dict, stage: str) -> list[Path]:
    runs = path(cfg, "runs_dir")
    return {
        "download": [],  # never deleted automatically (GBs); remove data/raw/<source> by hand
        "verify_convert": [path(cfg, "dataset_dir")],
        "train_detector": [runs / "detector"],
        "build_crops": [path(cfg, "crops_dir")],
        "train_classifier": [runs / "classifier"],
        "evaluate_calibrate": [runs / "eval"],
        "package": [path(cfg, "models_dir") / ".last_package.json"],
    }[stage]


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
class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def serve_dir(root: Path) -> tuple[http.server.ThreadingHTTPServer, str]:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_QuietHandler, directory=str(root)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def smoke_config(work: Path, base_cfg: dict, base_url: str, src: Path) -> dict:
    cfg = json.loads(json.dumps(base_cfg))
    cfg["paths"]["work_dir"] = str(work)
    oi = cfg["sources"]["openimages"]
    oi.update(class_descriptions_url=f"{base_url}/oi/csv/class-descriptions-boxable.csv",
              bbox_csv={"train": f"{base_url}/oi/csv/oidv6-train-annotations-bbox.csv",
                        "validation": f"{base_url}/oi/csv/validation-annotations-bbox.csv",
                        "test": f"{base_url}/oi/csv/test-annotations-bbox.csv"},
              image_url=base_url + "/oi/{subset}/{image_id}.jpg", max_failed_fraction=0.1,
              max_images={"train": 20, "validation": 8, "test": 8}, negative_fraction=0.2)
    g = cfg["sources"]["gtsrb"]
    for k, fn in (("train", "GTSRB_Final_Training_Images.zip"), ("test", "GTSRB_Final_Test_Images.zip"),
                  ("test_gt", "GTSRB_Final_Test_GT.zip")):
        g["files"][k] = {"url": f"{base_url}/gtsrb/{fn}", "size": (src / "gtsrb" / fn).stat().st_size}
    cfg["sources"]["dfg"]["enabled"] = False
    cfg["sources"]["local_crops"].update(enabled=True, local_crops_dir=str(src / "local_crops"), min_count=10)
    for name in ("own_frames", "own_crops"):
        cfg["sources"][name].update(enabled=True, own_dir=str(src / "own"))
    cfg["sources"]["own_frames"]["repeat_positive_train"] = 2
    cfg["sources"]["synthetic"].update(enabled=True, per_class_train=3, per_class_val=1)
    cfg["detector"]["base"] = "yolov8n.pt"
    cfg["calibrate"]["baseline"] = {}
    cfg["resources"].update(torch_threads=min(4, cfg["resources"].get("torch_threads", 4)), workers=0, io_workers=2,
                            download_threads=4)
    cfg["download"].update(image_retries=1)
    cfg["detector"].update(epochs=1, imgsz=160, batch=4, patience=5, mosaic=0.0)
    cfg["convert"].update(min_box_px=3)
    cfg["classifier"].update(epochs=1, imgsz=64, batch=16, patience=5)
    cfg["crops"].update(hard_negative_conf=0.001, min_crop_px=6, max_per_class_train=60, min_per_class_train=10,
                        max_per_class_eval=20, openimages_unknown_max=40, openimages_light_max=40,
                        hard_negative_max_images=20)
    cfg["crops"]["not_a_sign"]["max_train"] = 60
    cfg["calibrate"].update(min_accept_support=1, min_accept_support_class=1, det_conf_min=0.001)
    return cfg


def run_smoke(base_cfg: dict, notifier: Notifier | None, keep: bool) -> int:
    from .data.synthetic import make_gtsrb_archives, make_local_crops, make_openimages_source, make_own

    work = Path(os.environ.get("SIGNS_SMOKE_DIR") or Path(base_cfg["paths"]["work_dir"]) / "smoke")
    if work.exists() and not keep:
        for sub in ("data", "runs", "models", "state", "synthetic_src", "predictions"):
            shutil.rmtree(work / sub, ignore_errors=True)
    src = work / "synthetic_src"
    if not src.exists():
        make_openimages_source(src / "oi")
        make_gtsrb_archives(src / "gtsrb")
        make_local_crops(src / "local_crops")
        make_own(src / "own")
    srv, url = serve_dir(src)
    try:
        cfg = smoke_config(work, base_cfg, url, src)
        setup_logging(cfg)
        t0 = time.time()
        Pipeline(cfg, notifier).run_all()
    finally:
        srv.shutdown()
    from .inference.predict import main as predict_main

    pk = read_json(path(cfg, "models_dir") / ".last_package.json")
    img = next(iter(sorted((path(cfg, "dataset_dir") / "images" / "test").glob("*.jpg"))))
    predict_main([str(img), "--det", pk["files"]["detector"]["weights"], "--cls",
                  pk["files"]["classifier"]["weights"], "--out", str(work / "predictions")])
    required = ["model_type", "name", "version", "created_at", "framework", "base", "classes", "imgsz", "datasets",
                "metrics", "thresholds", "sha256", "taxonomy_version"]
    missing = []
    for kind in ("detector", "classifier"):
        card = read_json(Path(pk["files"][kind]["card"]))
        missing += [f"{kind}.{k}" for k in required if k not in card]
        missing += [f"{kind}.thresholds.per_class"] if "per_class" not in card["thresholds"] else []
    cls_card = read_json(Path(pk["files"]["classifier"]["card"]))
    missing += [] if "crop_pad_ratio" in cls_card else ["classifier.crop_pad_ratio"]
    missing += [] if cls_card["thresholds"].get("reject_class") == "not_a_sign" else ["classifier.reject_class"]
    inst = Path(pk["files"]["install_dir"])
    for f in ("model_signs.pt", "model_signs.json", "model_signs_classifier.pt", "model_signs_classifier.json",
              "INSTALL.md", "taxonomy.yaml"):
        if not (inst / f).exists():
            missing.append(f"install/{f}")
    print(f"\nSMOKE {'OK' if not missing else 'FAILED'} in {fmt_dur(time.time() - t0)} - classifier classes: "
          f"{cls_card['classes']}\n  bundle: {pk['bundle']}\n  missing: {missing or 'none'}")
    return 0 if not missing else 1


# ============================================================================ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="signs.pipeline", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", help="all | status | reset | notify-test | preflight | smoke | <stage>")
    ap.add_argument("stage", nargs="?", help="stage name for reset")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--no-mail", action="store_true", help="do not send e-mails (log only)")
    ap.add_argument("--mail", action="store_true", help="smoke: send e-mails (default off for smoke)")
    ap.add_argument("--force", action="store_true", help="run a single stage even if marked done")
    ap.add_argument("--purge", action="store_true", help="reset: also delete the stage outputs")
    ap.add_argument("--keep", action="store_true", help="smoke: keep previous smoke outputs")
    ap.add_argument("--skip-preflight", action="store_true", help="do not check RAM/disk before running")
    ap.add_argument("--force-concurrent", action="store_true",
                    help="start even if viasafe-pothole-train is still running (not recommended)")
    a = ap.parse_args(argv)

    def _sigterm(*_):  # docker stop -> clean "interrupted" state, resumable
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _sigterm)
    for envf in (os.environ.get("SIGNS_ENV_FILE"), DEFAULT_CONFIG.parent / ".env"):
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
        return run_smoke(cfg, make_notifier(cfg, dry_run=not a.mail), a.keep)

    setup_logging(cfg)
    notifier = make_notifier(cfg, dry_run=a.no_mail)
    if cmd == "preflight":
        preflight(cfg, notifier, force_concurrent=a.force_concurrent)
        print("preflight OK")
        return 0
    stage = a.command.replace("-", "_")
    if cmd != "all" and stage not in STAGES:
        ap.error(f"unknown command {a.command!r}")
    if not a.skip_preflight:
        preflight(cfg, notifier, force_concurrent=a.force_concurrent)
    with Lock(path(cfg, "state_file").with_suffix(".lock")):
        p = Pipeline(cfg, notifier)
        try:
            if cmd == "all":
                p.run_all()
            else:
                p.run_stage(stage, force=a.force)
        except KeyboardInterrupt:
            LOG.warning("interrupted - rerun to resume")
            return 130
        except Exception:  # noqa: BLE001
            LOG.error("pipeline stopped:\n%s", traceback.format_exc())
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
