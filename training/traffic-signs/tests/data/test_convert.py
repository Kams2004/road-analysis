import csv
import json
from pathlib import Path

import yaml
from PIL import Image

from signs.data import verify_convert as vc


def test_yolo_labels_tiny_and_classes():
    boxes = [{"label": "Traffic sign", "xyxy": [0.1, 0.1, 0.2, 0.2]},
             {"label": "Stop sign", "xyxy": [0.3, 0.3, 0.4, 0.4]},
             {"label": "Traffic light", "xyxy": [0.5, 0.5, 0.505, 0.51]},     # 0.5 % of 1000 px at 960 -> tiny
             {"label": "Accordion", "xyxy": [0.1, 0.1, 0.2, 0.2]},
             {"label": "Traffic sign", "xyxy": [0.2, 0.2, 0.1, 0.3]}]
    cls_map = {"Traffic sign": "traffic_sign", "Stop sign": "traffic_sign", "Traffic light": "traffic_light"}
    rows, rej, sides = vc.yolo_labels(boxes, cls_map, {"traffic_sign": 0, "traffic_light": 1}, 1000, 800, 960, 6)
    assert [r[0] for r in rows] == [0, 0]  # stop sign -> traffic_sign
    assert rej == {"too small at imgsz": 1, "unmapped class": 1, "empty/negative size": 1}
    cx, cy, w, h = rows[0][1:]
    assert abs(cx - 0.15) < 1e-9 and abs(w - 0.1) < 1e-9


def _fake_download(cfg, tmp_path):
    from tests_helpers import fake_openimages_download

    raw = fake_openimages_download(cfg, tmp_path, {"train": 8, "validation": 3, "test": 3})
    first = sorted((raw / "images" / "train").glob("*.jpg"))[0]   # a truncated image must be rejected
    first.write_bytes(first.read_bytes()[:200])


def test_full_conversion(cfg, tmp_path, notifier):
    cfg["detector"]["imgsz"] = 320
    _fake_download(cfg, tmp_path)
    info = vc.run(cfg, notifier)
    out = Path(info["dataset"])
    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["names"] == {0: "traffic_sign", 1: "traffic_light"} and data["nc"] == 2
    man = list(csv.DictReader(open(out / "manifest.csv")))
    assert {m["split"] for m in man} == {"train", "val", "test"}   # official splits kept (validation -> val)
    assert any(m["use"] == "background" for m in man)           # hard-negative street images, empty labels
    for m in man:
        lab = out / "labels" / m["split"] / (m["uid"] + ".txt")
        lines = [ln.split() for ln in lab.read_text().splitlines()]
        assert len(lines) == int(m["n_boxes"])
        assert all(t[0] in ("0", "1") and all(0 <= float(v) <= 1 for v in t[1:]) for t in lines)
        with Image.open(out / m["image"]) as im:
            assert im.size == (int(m["w"]), int(m["h"]))
    objs = [json.loads(ln) for ln in (out / "objects.jsonl").read_text().splitlines()]
    assert any(o["objects"] for o in objs) and {o["uid"] for o in objs} == {m["uid"] for m in man}
    rej = list(csv.DictReader(open(out / "rejected.csv")))
    assert any("corrupt" in r["reason"] for r in rej) and any("not downloaded" in r["reason"] for r in rej)
    assert notifier.sent and "converted" in notifier.sent[0][0]
    # resumable: a second run is served from the cache
    calls = []
    orig = vc.convert_one
    vc.convert_one = lambda job: calls.append(job) or orig(job)
    try:
        vc.run(cfg, notifier)
    finally:
        vc.convert_one = orig
    assert calls == []
