"""Shared test helpers (importable because conftest puts tests/ on sys.path)."""
import json
import random
import shutil
from pathlib import Path


def fake_openimages_download(cfg, tmp_path, n=None):
    """Lay out <raw>/openimages exactly as the download stage would (selection_*.jsonl + images)."""
    from signs.data import openimages as oi
    from signs.data.synthetic import make_openimages_source

    src = make_openimages_source(tmp_path / "oi_src", n=n or {"train": 10, "validation": 4, "test": 5})
    raw = Path(cfg["paths"]["work_dir"]) / "data" / "raw" / "openimages"
    s = cfg["sources"]["openimages"]
    tm = oi.resolve_mids(src / "csv" / "class-descriptions-boxable.csv", list(s["classes"]))
    nm = oi.resolve_mids(src / "csv" / "class-descriptions-boxable.csv", s["negative_classes"])
    for subset, fn in (("train", "oidv6-train-annotations-bbox.csv"), ("validation", "validation-annotations-bbox.csv"),
                       ("test", "test-annotations-bbox.csv")):
        t, p = oi.filter_pass1(src / "csv" / fn, tm, nm)
        items = oi.select_images(t, p, list(nm), s, subset, random.Random(0))
        objs = oi.collect_objects(src / "csv" / fn, {i["id"] for i in items}, nm)
        (raw / "images" / subset).mkdir(parents=True, exist_ok=True)
        with open(raw / f"selection_{subset}.jsonl", "w") as f:
            for it in items:
                it["objects"] = objs.get(it["id"], [])
                f.write(json.dumps(it) + "\n")
                if (src / subset / f"{it['id']}.jpg").exists():
                    shutil.copy(src / subset / f"{it['id']}.jpg", raw / "images" / subset)
    return raw


def fake_detector_dataset(cfg, tmp_path, n=None):
    """Small detector dataset (data/yolo) from synthetic Open Images through the real converter."""
    from signs.data import verify_convert as vc

    fake_openimages_download(cfg, tmp_path, n)
    cfg["detector"]["imgsz"] = 320
    cfg["convert"]["min_box_px"] = 3
    return vc.run(cfg, None)
