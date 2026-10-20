"""Fine-tuning overlay (overlays/finetune_cameroon.yaml): `extends`, `group_regex`, `oversample`, extra train args."""
import csv
from pathlib import Path

import yaml

from pothole.common import PROJECT_DIR, load_config, path
from pothole.data import verify_convert as vc
from pothole.data.synthetic import make_yolo_source
from pothole.detection import train_detector

OVERLAY = PROJECT_DIR / "overlays" / "finetune_cameroon.yaml"


def test_overlay_extends_base_config(monkeypatch):
    monkeypatch.delenv("POTHOLE_WORK_DIR", raising=False)
    base, ft = load_config(), load_config(OVERLAY)
    assert set(base["sources"]) < set(ft["sources"]) and ft["sources"]["cameroon"]["oversample"] == 3
    assert ft["paths"]["dataset_dir"] != base["paths"]["dataset_dir"]
    assert ft["paths"]["state_file"] != base["paths"]["state_file"]
    assert ft["paths"]["raw_dir"] == base["paths"]["raw_dir"]          # public downloads are reused
    assert ft["detector"]["imgsz"] == 640 and ft["detector"]["base"] == "model_pothole_old.pt"
    assert ft["detector"]["hsv_h"] == base["detector"]["hsv_h"]        # untouched keys inherited
    assert "extends" not in ft


def test_overlay_cli_override_and_nested_extends(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: " + str(PROJECT_DIR / "config.yaml") + "\ndetector: {epochs: 7}\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\ndetector: {batch: 2}\n")
    c = load_config(tmp_path / "b.yaml", ["detector.epochs=9"])
    assert c["detector"]["epochs"] == 9 and c["detector"]["batch"] == 2 and c["detector"]["imgsz"] == 640


def test_group_regex():
    rx = r"^(.+?__[zn]\d+)__t\d+"
    assert vc._group("cm", "LTTR_458-abc123__z003__t00012500", 1, rx) == "cm:LTTR_458-abc123__z003"
    assert vc._group("cm", "other_00042", 1, rx) == "cm:other_00042"            # no match -> default rule
    assert vc._group("cm", "G0010033", 30, None) == "cm:334"


def test_cameroon_source_groups_and_oversample(cfg, tmp_path, notifier):
    raw = Path(cfg["paths"]["work_dir"]) / "data" / "raw"
    src = raw / "cm" / "extracted"
    make_yolo_source(raw / "pub" / "extracted", n=12)
    # 6 zones x 3 frames, kit-style names; different content per image so dedup keeps them
    from PIL import Image
    import numpy as np
    rng = np.random.default_rng(1)
    for sp in ("train",):
        (src / sp / "images").mkdir(parents=True)
        (src / sp / "labels").mkdir(parents=True)
    for z in range(1, 7):
        for t in range(3):
            stem = f"vidA-abc123__z{z:03d}__t{t * 1500:08d}"
            Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)).save(src / "train" / "images" / f"{stem}.jpg")
            (src / "train" / "labels" / f"{stem}.txt").write_text("0 0.5 0.7 0.2 0.1\n")
    cfg["sources"] = {
        "pub": {"enabled": True, "type": "local", "format": "yolo_dirs", "group_size": 1},
        "cm": {"enabled": True, "type": "local", "format": "yolo_dirs", "group_size": 1,
               "group_regex": r"^(.+?__[zn]\d+)__t\d+", "oversample": 3},
    }
    info = vc.run(cfg, notifier)
    out = Path(info["dataset"])
    man = [m for m in csv.DictReader(open(out / "manifest.csv")) if m["source"] == "cm"]
    assert len(man) == 18
    g2s = {}
    for m in man:
        assert m["group"].startswith("cm:vidA-abc123__z")
        assert g2s.setdefault(m["group"], m["split"]) == m["split"]           # zone never straddles splits
    assert len(g2s) == 6
    n_train = sum(1 for m in man if m["split"] == "train")
    copies = list((out / "images" / "train").glob("cm__*__os*.jpg"))
    assert len(copies) == 2 * n_train and all((out / "labels" / "train" / (c.stem + ".txt")).exists() for c in copies)
    assert not list((out / "images" / "val").glob("*__os*")) and not list((out / "images" / "test").glob("*__os*"))
    rep = yaml.safe_load((out / "report.json").read_text())
    assert rep["oversampled_train_copies"] == {"cm": 2 * n_train}


def test_finetune_train_args(cfg, notifier, monkeypatch):
    ds = path(cfg, "dataset_dir")
    ds.mkdir(parents=True)
    (ds / "data.yaml").write_text("names: {0: pothole}\n")
    cfg["detector"].update(multi_scale=0.25, lr0=0.002, cos_lr=True)
    seen = {}
    monkeypatch.setattr(train_detector, "train_yolo", lambda c, n, **kw: seen.update(kw) or {})
    train_detector.run(cfg, notifier)
    a = seen["train_args"]
    assert a["multi_scale"] == 0.25 and a["lr0"] == 0.002 and a["cos_lr"] is True and "freeze" not in a
