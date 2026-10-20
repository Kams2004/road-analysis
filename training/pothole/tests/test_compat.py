"""On-disk / CLI contract with already-running servers.

A server started with an older code layout must be able to rsync this code, `./run.sh build`, `./run.sh all` and
RESUME: same stage names + order, same config keys, same work-dir layout, same CLI entry points. If one of these
tests fails, the change breaks resuming a running training - do not "fix" the test, fix the change.
"""
import importlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

from pothole import pipeline as pl
from pothole.common import PROJECT_DIR, load_config, path
from pothole.common.notify import make_notifier

STAGES = ["download", "verify_convert", "train_detector", "build_crops", "train_classifier", "train_severity",
          "evaluate_calibrate", "package"]

# flattened config.yaml keys of the first deployed version (may grow, must never shrink / be renamed)
CONFIG_KEYS = {
    "project", "sources",
    "paths.work_dir", "paths.raw_dir", "paths.dataset_dir", "paths.crops_dir", "paths.runs_dir", "paths.models_dir",
    "paths.weights_dir", "paths.state_file", "paths.log_dir",
    "resources.torch_threads", "resources.workers", "resources.io_workers",
    "preflight.enabled", "preflight.min_available_ram_gb", "preflight.min_free_disk_gb", "preflight.max_load_per_cpu",
    "notify.enabled", "notify.backoff_s", "notify.download_milestones", "notify.download_min_interval_s",
    "notify.progress_every_pct", "notify.retries", "notify.subject_prefix",
    "download.chunk_mb", "download.delete_archives_after_extract", "download.max_retries", "download.timeout_s",
    "download.verify_zip_crc",
    "convert.box_tolerance", "convert.dedup_hamming", "convert.jpeg_quality", "convert.max_side", "convert.min_box_px",
    "convert.min_image_side", "convert.negative_fraction", "convert.seed", "convert.split",
    "detector.base", "detector.batch", "detector.cache", "detector.close_mosaic", "detector.degrees",
    "detector.epochs", "detector.fliplr", "detector.flipud", "detector.hsv_h", "detector.hsv_s", "detector.hsv_v",
    "detector.imgsz", "detector.mixup", "detector.mosaic", "detector.optimizer", "detector.patience",
    "detector.perspective", "detector.scale", "detector.shear", "detector.translate",
    "crops.hard_negative_conf", "crops.hard_negative_iou", "crops.hard_negative_max_per_image",
    "crops.hard_negative_share", "crops.hard_negative_splits", "crops.max_side", "crops.min_crop_px",
    "crops.pad_ratio", "crops.random_patches_per_image",
    "classifier.base", "classifier.batch", "classifier.epochs", "classifier.fliplr", "classifier.hsv_h",
    "classifier.hsv_s", "classifier.hsv_v", "classifier.imgsz", "classifier.patience",
    "severity.base", "severity.batch", "severity.enabled", "severity.epochs", "severity.imgsz", "severity.path",
    "calibrate.det_conf_min", "calibrate.iou_match", "calibrate.max_recall_loss", "calibrate.min_accept_support",
    "calibrate.target_precision",
    "package.version",
}


@pytest.fixture
def wcfg(monkeypatch):
    monkeypatch.delenv("POTHOLE_WORK_DIR", raising=False)
    c = load_config()
    c["paths"]["work_dir"] = "/work"
    return c


def _project_file(name: str) -> Path | None:
    for d in (PROJECT_DIR, Path("/project")):  # /project = read-only project mount inside the container
        if (d / name).is_file():
            return d / name
    return None


def test_stage_names_and_order_unchanged():
    assert pl.STAGES == STAGES
    fns = pl._stage_fns()
    assert list(fns) == STAGES and all(callable(f) for f in fns.values())


def test_stage_modules_live_in_their_model_package():
    where = {s: f.__module__ for s, f in pl._stage_fns().items()}
    assert where["train_detector"].startswith("pothole.detection.")
    for s in ("build_crops", "train_classifier", "train_severity"):
        assert where[s].startswith("pothole.classification."), (s, where[s])
    assert where["download"].startswith("pothole.data.") and where["verify_convert"].startswith("pothole.data.")
    assert where["evaluate_calibrate"].startswith("pothole.evaluation.")
    assert where["package"].startswith("pothole.packaging.")


def test_config_keys_only_grow():
    c = load_config()
    have = set()
    for k, v in c.items():
        if isinstance(v, dict) and k != "sources":
            have |= {f"{k}.{kk}" for kk in v}
        else:
            have.add(k)
    assert not CONFIG_KEYS - have, f"removed/renamed config keys: {sorted(CONFIG_KEYS - have)}"


def test_work_dir_layout_unchanged(wcfg):
    from pothole.classification import train_classifier
    from pothole.detection import train_detector

    w = Path("/work")
    assert path(wcfg, "state_file") == w / "state" / "pipeline_state.json"
    assert path(wcfg, "dataset_dir") == w / "data" / "yolo"
    assert path(wcfg, "crops_dir") == w / "data" / "crops"
    assert path(wcfg, "models_dir") == w / "models"
    assert path(wcfg, "log_dir") == w / "logs"
    # the running detector resumes from exactly this file
    assert train_detector.run_root(wcfg) / "train" / "weights" / "last.pt" == \
        w / "runs" / "detector" / "train" / "weights" / "last.pt"
    assert train_detector.best_weights(wcfg) == w / "runs" / "detector" / "train" / "weights" / "best.pt"
    assert train_classifier.run_root(wcfg) == w / "runs" / "classifier"
    assert train_classifier.best_weights(wcfg) == w / "runs" / "classifier" / "train" / "weights" / "best.pt"
    targets = {s: pl.purge_targets(wcfg, s) for s in STAGES}
    assert targets["train_detector"] == [w / "runs" / "detector"]
    assert targets["build_crops"] == [w / "data" / "crops"]
    assert targets["train_classifier"] == [w / "runs" / "classifier"]
    assert targets["train_severity"] == [w / "runs" / "severity", w / "data" / "severity"]
    assert targets["evaluate_calibrate"] == [w / "runs" / "eval"]
    assert targets["package"] == [w / "models" / ".last_package.json"]


def test_notifications_log_location(cfg):
    assert make_notifier(cfg, dry_run=True).log_path == path(cfg, "log_dir") / "notifications.log"


def test_install_file_names_unchanged():
    from pothole.packaging import package

    assert package.INSTALL_NAMES == {"detector": "model_pothole", "classifier": "model_pothole_classifier"}


def test_old_state_file_resumes_at_train_detector(cfg, notifier):
    """A state file written by the previous layout while train_detector was running (then `./run.sh stop`)."""
    sp = path(cfg, "state_file")
    sp.parent.mkdir(parents=True)
    old = {"created": "2026-10-13T08:00:00Z", "stages": {s: {"status": "pending", "attempts": 0} for s in STAGES}}
    for s in ("download", "verify_convert"):
        old["stages"][s] = {"status": "done", "attempts": 1, "seconds": 100, "info": {}}
    old["stages"]["train_detector"] = {"status": "interrupted", "attempts": 1, "error": "KeyboardInterrupt: "}
    sp.write_text(json.dumps(old))
    ran = []
    fns = {s: (lambda s: lambda c, n: ran.append(s) or {})(s) for s in STAGES}
    pl.Pipeline(cfg, notifier, fns).run_all()
    assert ran == STAGES[2:]
    st = json.loads(sp.read_text())["stages"]
    assert st["train_detector"]["attempts"] == 2 and st["download"]["seconds"] == 100


def test_cli_entry_points_exist():
    # entrypoint.sh: python -m pothole.pipeline / python -m pothole.inference.predict
    for mod in ("pothole.pipeline", "pothole.inference.predict", "pothole.__main__"):
        assert importlib.util.find_spec(mod) is not None, mod
    # run.sh preflight: from pothole.pipeline import preflight; from pothole.common import load_config
    assert callable(importlib.import_module("pothole.pipeline").preflight)
    assert callable(importlib.import_module("pothole.common").load_config)
    assert callable(importlib.import_module("pothole.inference.predict").main)


def test_shell_scripts_reference_valid_modules_and_stages():
    ep, rs = _project_file("entrypoint.sh"), _project_file("run.sh")
    if not ep or not rs:
        pytest.skip("project scripts not mounted")
    mods = set(re.findall(r"python -m (pothole[\w.]*)", ep.read_text() + rs.read_text()))
    assert "pothole.pipeline" in mods
    for m in mods:
        assert importlib.util.find_spec(m) is not None, m
    case_line = next(ln for ln in rs.read_text().splitlines() if ln.strip().startswith("all|download|"))
    for s in STAGES:
        assert f"|{s}|" in case_line or case_line.strip().startswith(f"{s}|") or f"|{s})" in case_line, s
