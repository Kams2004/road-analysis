import json

from pothole.common import path
from pothole.packaging import package

CARD_KEYS = ["model_type", "name", "version", "created_at", "framework", "base", "classes", "imgsz", "datasets",
             "metrics", "thresholds", "sha256"]


def _fake_outputs(cfg):
    runs = path(cfg, "runs_dir")
    for k in ("detector", "classifier"):
        w = runs / k / "train" / "weights"
        w.mkdir(parents=True)
        (w / "best.pt").write_bytes(k.encode() * 100)
    cal = {"decision_rule": "x", "combined": {"auto_accept_precision": 0.97, "recall_loss": 0.01, "share_review": 0.2},
           "det": {"auto_accept": 0.8, "auto_reject": 0.05, "accept_info": {}},
           "cls": {"auto_accept": 0.9, "auto_reject": 0.2, "accept_info": {}}}
    (runs / "eval").mkdir(parents=True)
    (runs / "eval" / "evaluation.json").write_text(json.dumps(
        {"test_images": 10, "detector": {"mAP50": 0.5}, "classifier": {"accuracy": 0.9}, "calibration": cal}))


def test_package_cards_install_and_versioning(cfg, notifier):
    _fake_outputs(cfg)
    info = package.run(cfg, notifier)
    assert info["version"] == "v1"
    det = json.loads(open(info["files"]["detector"]["card"]).read())
    cls = json.loads(open(info["files"]["classifier"]["card"]).read())
    for c in (det, cls):
        assert list(c)[:12] == CARD_KEYS
        assert set(c["thresholds"]) == {"auto_accept", "auto_reject", "target_precision"}
    assert det["model_type"] == "detector" and det["name"] == "pothole_det" and det["classes"] == ["pothole"]
    assert det["imgsz"] == 640 and det["thresholds"]["auto_accept"] == 0.8
    assert cls["classes"] == ["not_pothole", "pothole"] and cls["imgsz"] == 224 and cls["thresholds"]["auto_reject"] == 0.2
    assert cls["crop_pad_ratio"] == cfg["crops"]["pad_ratio"]
    assert det["sha256"] == package.sha256(path(cfg, "models_dir") / "pothole_det_v1.pt")
    inst = path(cfg, "models_dir") / "install" / "v1"
    for n in ("model_pothole", "model_pothole_classifier"):
        card = json.loads((inst / f"{n}.json").read_text())
        assert card["sha256"] == package.sha256(inst / f"{n}.pt")
    assert "api/models" in (inst / "INSTALL.md").read_text()
    assert package.run(cfg, notifier)["version"] == "v1"  # idempotent
    (path(cfg, "runs_dir") / "detector" / "train" / "weights" / "best.pt").write_bytes(b"new")
    assert package.run(cfg, notifier)["version"] == "v2"
    assert any("ready" in s and "scp" in t for s, t in notifier.sent)
