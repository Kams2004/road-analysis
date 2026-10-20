from pathlib import Path

import numpy as np

from pothole.common import path
from pothole.detection import evaluate as det_eval
from pothole.detection import train_detector


def test_match_predictions():
    pred = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], float)
    conf = np.array([0.5, 0.9, 0.8])
    gt = np.array([[0, 0, 10, 10]], float)
    tp, gid = det_eval.match_predictions(pred, conf, gt, 0.5)
    assert tp.tolist() == [False, True, False] and gid.tolist() == [-1, 0, -1]


def test_detector_trains_into_the_resumable_run_dir(cfg, notifier, monkeypatch):
    """The detector must keep training in <runs>/detector/train (last.pt there is what `all` resumes from)."""
    ds = path(cfg, "dataset_dir")
    ds.mkdir(parents=True)
    (ds / "data.yaml").write_text("names: {0: pothole}\n")
    seen = {}

    def fake_train_yolo(cfg_, n, **kw):
        seen.update(kw)
        return {"status": "trained"}

    monkeypatch.setattr(train_detector, "train_yolo", fake_train_yolo)
    assert train_detector.run(cfg, notifier) == {"status": "trained"}
    work = Path(cfg["paths"]["work_dir"])
    assert seen["run_root"] == work / "runs" / "detector"
    assert seen["title"] == "detector" and seen["base"] == cfg["detector"]["base"]
    assert seen["data"] == str(work / "data" / "yolo" / "data.yaml")
    assert seen["train_args"]["epochs"] == int(cfg["detector"]["epochs"])
    assert seen["keys"] is train_detector.DET_KEYS
    assert train_detector.best_weights(cfg) == work / "runs" / "detector" / "train" / "weights" / "best.pt"
