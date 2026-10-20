import csv
import random
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from signs.classification import build_crops as bc
from signs.classification.cropping import attribute_category, crop_box, ioa, padded_crop
from signs.classification.sources import gtsrb_records, local_records
from signs.classification.train_classifier import train_args
from signs.data.synthetic import make_gtsrb_archives, make_local_crops
from signs.data.taxonomy import load_taxonomy


def _extract_gtsrb(cfg, tmp_path):
    arch = make_gtsrb_archives(tmp_path / "arch", tracks=4, frames=3, n_test=2)
    root = Path(cfg["paths"]["work_dir"]) / "data" / "raw" / "gtsrb" / "extracted"
    for key, fn in (("train", "GTSRB_Final_Training_Images.zip"), ("test", "GTSRB_Final_Test_Images.zip"),
                    ("test_gt", "GTSRB_Final_Test_GT.zip")):
        zipfile.ZipFile(arch / fn).extractall(root / key)
    return root


def test_crop_matches_backend_rule():
    # px = round(r*(x2-x1)), py = round(r*(y2-y1)) around the int box, clipped, not squared
    assert crop_box(10.7, 20.2, 110.9, 60.0, 1000, 1000, 0.15) == (0, 14, 125, 66)
    assert crop_box(950, 980, 1000, 1000, 1000, 1000, 0.2) == (940, 976, 1000, 1000)
    assert padded_crop(Image.new("RGB", (200, 100)), (50, 40, 150, 60), 0.15).size == (130, 26)


def test_ioa_and_attribution():
    objs = [("Person", (0, 0, 100, 200)), ("Tree", (300, 0, 400, 100))]
    assert attribute_category((10, 10, 50, 50), objs, 0.5) == "Person"
    assert attribute_category((290, 10, 320, 40), objs, 0.5) == "Tree"   # 2/3 inside the tree
    assert attribute_category((150, 10, 200, 50), objs, 0.5) == "other"
    assert ioa(np.array([[0, 0, 10, 10]]), np.zeros((0, 4))).shape == (1, 0)


def test_gtsrb_track_split_and_test_gt(cfg, tmp_path):
    root = _extract_gtsrb(cfg, tmp_path)
    recs = gtsrb_records(root, load_taxonomy(), 0.25, 0)
    tracks = {}
    for r in recs:
        if r["split"] != "test":
            key = (r["code"], Path(r["src"]).name.split("_")[0])
            assert tracks.setdefault(key, r["split"]) == r["split"]   # a track never straddles train/val
    splits = Counter(r["split"] for r in recs)
    assert splits["val"] and splits["train"] > splits["val"] and splits["test"] == 12
    codes = {r["code"] for r in recs}
    assert {"stop", "give_way", "keep_left", "keep_right", "speed_limit_30", "general_caution"} == codes
    r = next(r for r in recs if r["split"] == "test")
    with Image.open(r["src"]) as im:
        assert r["box"][2] <= im.width and r["box"][3] <= im.height


def test_local_crops_mapping_and_full_frames(tmp_path):
    root = make_local_crops(tmp_path / "lc")
    recs, rep = local_records(root, load_taxonomy(), {"min_count": 10, "max_side_px": 400}, 0)
    c = Counter(r["code"] for r in recs)
    assert c == {"stop": 24, "traffic_light": 24}                # trafficlight + traffic_light merged
    assert rep["skipped_full_frames"] == {"crosswalk": 6}       # 720x576 frames are not crops
    assert "pothole" in rep["excluded_folders"] and "hairpin_curve_left" in rep["excluded_folders"]
    assert all(r["box"] is None for r in recs)


def test_balanced_take_and_not_a_sign_mix():
    rng = random.Random(0)
    recs = [{"kind": "objects", "category": c} for c in ["Person"] * 50 + ["Vehicle registration plate"] * 3]
    recs += [{"kind": "hard", "category": "other"} for _ in range(5)]
    recs += [{"kind": "random", "category": "random_patch"} for _ in range(100)]
    out = bc.take_not_a_sign(recs, 20, {"share_objects": 0.45, "share_hard": 0.35, "share_random": 0.2}, rng)
    k = Counter(r["kind"] for r in out)
    assert len(out) == 20 and k["hard"] == 5 and k["objects"] >= 9      # short hard share filled by others
    assert sum(r["category"] == "Vehicle registration plate" for r in out) == 3   # rare category kept


def test_no_horizontal_flip(cfg):
    assert cfg["classifier"]["fliplr"] == 0.0 and cfg["detector"]["fliplr"] == 0.0
    assert train_args(cfg)["fliplr"] == 0.0
    from signs.detection.train_detector import train_args as det_args
    assert det_args(cfg)["fliplr"] == 0.0


def test_build_crops_end_to_end(cfg, tmp_path, notifier):
    from tests_helpers import fake_detector_dataset

    _extract_gtsrb(cfg, tmp_path)
    fake_detector_dataset(cfg, tmp_path)
    cfg["sources"]["local_crops"].update(enabled=True, local_crops_dir=str(make_local_crops(tmp_path / "lc")),
                                         min_count=10)
    cfg["sources"]["dfg"]["enabled"] = False
    cfg["crops"].update(min_crop_px=6, max_per_class_train=30, min_per_class_train=8, max_per_class_eval=10)
    cfg["crops"]["not_a_sign"]["max_train"] = 40
    info = bc.run(cfg, notifier)
    out = Path(info["crops"])
    classes = sorted(p.name for p in (out / "train").iterdir())
    assert {"not_a_sign", "traffic_light", "unknown_sign", "stop", "keep_left", "keep_right"} <= set(classes)
    for s in ("train", "val", "test"):
        assert sorted(p.name for p in (out / s).iterdir()) == classes           # same folders in every split
        assert all(any((out / s / c).glob("*.jpg")) for c in classes)          # none empty
    for c in classes:
        n = len(list((out / "train" / c).glob("*.jpg")))
        assert n >= 8 and (n <= 40 if c == "not_a_sign" else n <= 30)
    rows = list(csv.DictReader(open(out / "crops.csv")))
    kinds = Counter(r["kind"] for r in rows if r["cls"] == "not_a_sign")
    assert kinds["objects"] and kinds["random"]
    cats = {r["category"] for r in rows if r["kind"] == "objects"}
    assert {"Person", "Vehicle registration plate"} & cats
    assert notifier.sent and "crops built" in notifier.sent[-1][0]
    assert bc.run(cfg, notifier)["status"] == "cached"
