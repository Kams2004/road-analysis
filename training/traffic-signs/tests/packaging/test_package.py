import json
import tarfile

from signs.common import path
from signs.packaging import package

CARD_KEYS = ["model_type", "name", "version", "created_at", "framework", "base", "classes", "imgsz", "datasets",
             "metrics", "thresholds", "sha256"]
CLS_NAMES = ["keep_left", "not_a_sign", "stop", "traffic_light", "unknown_sign"]


def _fake_outputs(cfg):
    runs = path(cfg, "runs_dir")
    for k in ("detector", "classifier"):
        w = runs / k / "train" / "weights"
        w.mkdir(parents=True)
        (w / "best.pt").write_bytes(k.encode() * 100)
    det_thr = {"auto_accept": 0.8, "auto_reject": 0.05, "target_precision": 0.95,
               "per_class": {"traffic_sign": {"auto_accept": 0.75, "auto_reject": 0.04, "support": 30,
                                              "precision": 0.96, "accept_info": {}},
                             "traffic_light": {"auto_accept": 0.7, "auto_reject": 0.06, "support": 25,
                                               "precision": 0.97, "accept_info": {}}}}
    cls_thr = {"auto_accept": 0.9, "auto_reject": 0.3, "target_precision": 0.95, "reject_class": "not_a_sign",
               "reject_class_threshold": 0.88, "unknown_class": "unknown_sign", "fallback_rule": "x",
               "per_class": {"stop": {"auto_accept": 0.6, "support": 40, "precision": 0.98, "test_predictions": 50},
                             "keep_left": {"auto_accept": 1.0, "support": 0, "precision": None}}}
    ev = {"test_images": 10, "detector": {"mAP50": 0.5, "mAP50_95": 0.3, "per_class": {"traffic_sign": {"mAP50": 0.5}}},
          "classifier": {"top1_acc": 0.9, "top5_acc": 0.99}, "classifier_names": CLS_NAMES,
          "thresholds": {"detector": det_thr, "classifier": cls_thr}, "decision_rule": "rule",
          "two_stage": {m: {"auto_accept_precision": 0.97, "recall_loss": 0.01, "share_review": 0.2}
                        for m in ("automatic", "assisted")},
          "false_positives_by_category": {"Person": {"detector_fp": 5, "after_classifier": 1, "auto_accepted": 0}},
          "not_a_sign_test_confusions": {"Tree": {"n": 4, "predicted_as_sign": 1}}}
    (runs / "eval").mkdir(parents=True)
    (runs / "eval" / "evaluation.json").write_text(json.dumps(ev))


def test_package_cards_install_and_versioning(cfg, notifier, monkeypatch):
    monkeypatch.delenv("HOST_SSH", raising=False)
    monkeypatch.delenv("HOST_MODELS_DIR", raising=False)
    _fake_outputs(cfg)
    info = package.run(cfg, notifier)
    assert info["version"] == "v1"
    det = json.loads(open(info["files"]["detector"]["card"]).read())
    cls = json.loads(open(info["files"]["classifier"]["card"]).read())
    for c in (det, cls):
        assert list(c)[:12] == CARD_KEYS
        assert {"auto_accept", "auto_reject", "target_precision", "per_class"} <= set(c["thresholds"])
        assert c["taxonomy_version"] == "1.1.0"
        assert all(d["license_note"] for d in c["datasets"])
    assert det["name"] == "signs_det" and det["classes"] == ["traffic_sign", "traffic_light"] and det["imgsz"] == 960
    assert det["thresholds"]["per_class"]["traffic_light"] == {"auto_accept": 0.7, "auto_reject": 0.06,
                                                               "support": 25, "precision": 0.97}
    assert [d["name"] for d in det["datasets"]] == [cfg["sources"]["openimages"]["name"],
                                                    cfg["sources"]["own_frames"]["name"]]
    assert cls["name"] == "signs_cls" and cls["classes"] == CLS_NAMES and cls["imgsz"] == 96
    assert cls["crop_pad_ratio"] == 0.15
    t = cls["thresholds"]
    assert t["reject_class"] == "not_a_sign" and t["reject_class_threshold"] == 0.88
    assert t["per_class"]["stop"]["auto_accept"] == 0.6 and t["per_class"]["keep_left"]["auto_accept"] == 1.0
    assert cls["labels"]["stop"]["fr"] == "Stop"
    assert cls["metrics"]["false_positives_by_category"]["Person"]["detector_fp"] == 5
    assert "GTSRB" in " ".join(d["name"] for d in cls["datasets"])
    inst = path(cfg, "models_dir") / "install" / "v1"
    for n in ("model_signs", "model_signs_classifier"):
        assert json.loads((inst / f"{n}.json").read_text())["sha256"] == package.sha256(inst / f"{n}.pt")
    assert (inst / "taxonomy.yaml").exists()
    assert "0.15" in (inst / "INSTALL.md").read_text()
    with tarfile.open(info["bundle"]) as tar:
        names = tar.getnames()
    assert "signs_models_v1/install/model_signs_classifier.json" in names
    assert package.run(cfg, notifier)["version"] == "v1"  # idempotent
    (path(cfg, "runs_dir") / "detector" / "train" / "weights" / "best.pt").write_bytes(b"new")
    assert package.run(cfg, notifier)["version"] == "v2"
    mail = [t for s, t in notifier.sent if "ready" in s][0]
    assert "scp ulrich@185.182.184.188:" in mail and "signs_models_v1.tar.gz" in mail and "Person 5->1" in mail
