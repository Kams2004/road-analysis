import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from pothole.data import verify_convert as vc
from pothole.data.synthetic import make_nienaber_source, make_yolo_source


def test_parse_nienaber_txt_paths_with_spaces(tmp_path):
    p = tmp_path / "simpleTrainFullPhotosSortedFullAnnotations.txt"
    p.write_text("Train data/Positive data/G0010033.JPG 2 1990 1406 66 14 1464 1442 92 16\n"
                 "Train data/Positive data/G0010034.JPG 1 10 20 30 40\n"
                 "garbage line\n")
    d = vc.parse_nienaber_txt(p)
    assert d["G0010033"] == [(1990, 1406, 66, 14), (1464, 1442, 92, 16)]
    assert d["G0010034"] == [(10, 20, 30, 40)]


@pytest.mark.parametrize("header,row,expect", [
    ("image_id,num_potholes,x,y,w,h", "G1,1,10,20,30,40", (10, 20, 30, 40)),
    ("filename,xmin,ymin,xmax,ymax", "G1.jpg,10,20,40,60", (10, 20, 30, 40)),
])
def test_read_box_csv_formats(tmp_path, header, row, expect):
    p = tmp_path / "b.csv"
    p.write_text(header + "\n" + row + "\n")
    assert vc._read_box_csv(p)["G1"] == [expect]


def test_read_box_csv_unknown_columns(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        vc._read_box_csv(p)


def test_detect_xy_convention():
    assert vc.detect_xy_convention([(3600, 10, 70, 10)], 3680, 2760) == "tl"
    assert vc.detect_xy_convention([(3670, 100, 60, 10), (20, 100, 60, 10)], 3680, 2760) == "center"


def _prepare_sources(cfg, tmp_path, dup=False):
    raw = Path(cfg["paths"]["work_dir"]) / "data" / "raw"
    make_yolo_source(raw / "yolo_src" / "extracted", n=12)
    make_nienaber_source(raw / "sa_src" / "extracted", n_pos=6, n_neg=4)
    if dup:  # same image in both sources -> must be de-duplicated
        a = raw / "sa_src" / "extracted" / "Dataset 1 (Simplex)" / "Dataset 1 (Simplex)" / "Train data" / "Positive data"
        src = sorted(a.glob("G00100*.JPG"))[0]
        shutil.copy(src, raw / "yolo_src" / "extracted" / "train" / "images" / "dupe.jpg")
        (raw / "yolo_src" / "extracted" / "train" / "labels" / "dupe.txt").write_text("0 0.5 0.8 0.1 0.1\n")
    cfg["sources"] = {
        "sa_src": {"enabled": True, "type": "local", "format": "nienaber", "group_size": 1},
        "yolo_src": {"enabled": True, "type": "local", "format": "yolo_dirs", "group_size": 1},
    }
    cfg["convert"]["negative_fraction"] = 0.2


def test_full_conversion(cfg, tmp_path, notifier):
    _prepare_sources(cfg, tmp_path, dup=True)
    info = vc.run(cfg, notifier)
    out = Path(info["dataset"])
    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["names"] == {0: "pothole"} and data["train"] == "images/train"
    man = list(csv.DictReader(open(out / "manifest.csv")))
    # every image has a label file, labels are valid YOLO, max side <= 1280
    for m in man:
        img = out / m["image"]
        assert img.exists()
        with Image.open(img) as im:
            assert max(im.size) <= 1280
        if m["use"] != "spare":
            lab = out / "labels" / m["split"] / (m["uid"] + ".txt")
            lines = [l.split() for l in lab.read_text().splitlines()]
            assert len(lines) == int(m["n_boxes"])
            for t in lines:
                assert t[0] == "0" and all(0 <= float(v) <= 1 for v in t[1:])
    # groups never cross splits
    g2s = {}
    for m in man:
        assert g2s.setdefault(m["group"], m["split"]) == m["split"]
    rej = list(csv.DictReader(open(out / "rejected.csv")))
    reasons = " | ".join(r["reason"] for r in rej)
    assert "corrupt" in reasons
    assert "label without image" in reasons
    assert "annotation without image" in reasons
    assert "positive-folder image without annotation" in reasons
    assert "duplicate of" in reasons
    rep = json.loads((out / "report.json").read_text())
    assert rep["duplicates_removed"] == 1
    assert sum(t["positive"] for t in rep["totals"].values()) > 0
    assert notifier.sent and "verified" in notifier.sent[0][0]
    # the 1600x1200 image was resized
    big = [m for m in man if m["orig_w"] == "1600"]
    assert big and big[0]["w"] == "1280"


def test_conversion_resumes_from_cache(cfg, tmp_path, notifier):
    _prepare_sources(cfg, tmp_path)
    vc.run(cfg, notifier)
    calls = []
    orig = vc.verify_one
    vc.verify_one = lambda job: calls.append(job) or orig(job)
    try:
        vc.run(cfg, notifier)
    finally:
        vc.verify_one = orig
    assert calls == []  # everything served from verify_cache.jsonl


def test_assign_splits_ratios_and_groups():
    items = []
    for g in range(100):
        for k in range(3):
            items.append({"rec": {"source": "s", "group": f"s:{g}", "src": f"{g}_{k}"}, "labels": [1] if g % 5 else []})
    vc.assign_splits(items, {"train": 0.7, "val": 0.15, "test": 0.15}, 42)
    n = {s: sum(1 for i in items if i["split"] == s) for s in vc.SPLITS}
    assert abs(n["train"] / 300 - 0.7) < 0.05 and abs(n["test"] / 300 - 0.15) < 0.05
    by_g = {}
    for i in items:
        assert by_g.setdefault(i["rec"]["group"], i["split"]) == i["split"]


def test_select_negatives_fraction():
    items = [{"rec": {"src": str(i)}, "split": "train", "labels": [1] if i < 80 else []} for i in range(200)]
    vc.select_negatives(items, 0.15, 0)
    bg = sum(1 for i in items if i["use"] == "background")
    assert bg == round(80 * 0.15 / 0.85)
    assert sum(1 for i in items if i["use"] == "spare") == 120 - bg


def test_dedup_hamming():
    rng = np.random.default_rng(0)
    a = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    b = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    items = [{"dhash": vc.dhash(a), "rec": {"src": "a"}}, {"dhash": vc.dhash(a.resize((60, 60))), "rec": {"src": "a2"}},
             {"dhash": vc.dhash(b), "rec": {"src": "b"}}]
    kept, dropped = vc.dedup(items, 10)
    assert [k["rec"]["src"] for k in kept] == ["a", "b"] and dropped[0]["dup_of"] == "a"


def test_box_validation(tmp_path):
    p = tmp_path / "x.jpg"
    Image.new("RGB", (400, 300), (90, 90, 90)).save(p)
    rec = {"source": "s", "src": str(p), "role": "pos", "group": "g", "note": "",
           "boxes": [("px_tl", 10, 10, 50, 40), ("px_tl", 390, 10, 50, 40),  # 2nd: far outside -> rejected
                     ("px_tl", 395, 10, 9, 20),  # slightly outside (tolerance) -> clipped
                     ("px_tl", 10, 10, 0, 5), ("norm_c", 0.5, 0.5, 0.001, 0.001)]}
    ccfg = {"max_side": 1280, "min_image_side": 64, "min_box_px": 3, "box_tolerance": 0.02, "jpeg_quality": 90}
    (tmp_path / "st").mkdir()
    r = vc.verify_one((rec, str(tmp_path / "st"), ccfg))
    assert r["ok"] and len(r["labels"]) == 2
    assert r["box_rejects"] == {"outside image": 1, "empty/negative size": 1, "too small": 1}
