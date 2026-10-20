import json
import zipfile

import numpy as np
import pytest

from potholeds.common.paths import frame_stem, parse_stem, slug, video_id
from potholeds.export import ls_export
from potholeds.export.split import assign_splits, group_key
from potholeds.frames.dedup import Deduper, area_resize, dhash, hamming
from potholeds.labels.convert import (ls_prediction, ls_to_yolo, parse_yolo_txt, xyxy_to_yolo, yolo_line, yolo_to_ls,
                                      yolo_to_xyxy)
from potholeds.export.platform import abs_url, rows_to_samples


def test_yolo_ls_roundtrip():
    b = xyxy_to_yolo(72, 288, 216, 432, 720, 576)
    assert b == pytest.approx((0.2, 0.625, 0.2, 0.25))
    v = yolo_to_ls(*b)
    assert v == pytest.approx({"x": 10.0, "y": 50.0, "width": 20.0, "height": 25.0, "rotation": 0})
    assert ls_to_yolo(v) == pytest.approx(b)
    assert yolo_to_xyxy(*b, 720, 576) == pytest.approx((72, 288, 216, 432))


def test_ls_to_yolo_clips_and_rejects_rotation():
    assert ls_to_yolo({"x": -5, "y": 90, "width": 20, "height": 20}) == pytest.approx((0.075, 0.95, 0.15, 0.1))
    with pytest.raises(ValueError):
        ls_to_yolo({"x": 1, "y": 1, "width": 2, "height": 2, "rotation": 30})


def test_yolo_txt_and_prediction():
    line = yolo_line(0, (0.5, 0.5, 0.1, 0.2))
    assert line == "0 0.500000 0.500000 0.100000 0.200000"
    assert parse_yolo_txt(line + "\nbad\n0 1 2\n") == [(0, 0.5, 0.5, 0.1, 0.2)]
    pr = ls_prediction([{"x1": 72, "y1": 288, "x2": 216, "y2": 432, "conf": 0.4, "p": 0.7}], 720, 576, "m1")
    r = pr["result"][0]
    assert pr["model_version"] == "m1" and pr["score"] == 0.7
    assert r["type"] == "rectanglelabels" and r["value"]["rectanglelabels"] == ["pothole"]
    assert (r["value"]["x"], r["value"]["y"], r["original_width"]) == (10.0, 50.0, 720)


def test_stems_and_groups():
    vid = video_id("LTTR 458 AV_24_04 (2).mp4", 50673294)
    assert vid.startswith("LTTR_458_AV_24_04_2-") and "__" not in vid
    assert slug("a__b  c") == "a_b_c"
    st = frame_stem(vid, "z", 3, 123.5)
    assert st == f"{vid}__z003__t00123500"
    assert parse_stem(st) == {"group": f"{vid}__z003", "video": vid, "kind": "z", "seg": 3, "t": 123.5}
    assert group_key(st) == f"{vid}__z003" and group_key(st, "video") == vid and group_key("x") == "x"
    import re
    assert re.match(ls_export.group_regex(), st).group(1) == f"{vid}__z003"


def test_split_keeps_groups_together_and_balances():
    items = []
    for v in range(3):
        for z in range(1, 9):
            for t in range(6):
                items.append((frame_stem(f"vid{v}-abc", "z", z, t * 2.0), 1 if t % 2 else 0))
        for n in range(1, 5):
            for t in range(3):
                items.append((frame_stem(f"vid{v}-abc", "n", n, t * 4.0), 0))
    sp = assign_splits(items, seed=1)
    groups = {}
    for stem, s in sp.items():
        groups.setdefault(group_key(stem), set()).add(s)
    assert all(len(v) == 1 for v in groups.values())           # no group straddles splits
    n = len(items)
    share = {s: sum(1 for x in sp.values() if x == s) / n for s in ("train", "val", "test")}
    assert 0.6 <= share["train"] <= 0.8 and share["val"] > 0.08 and share["test"] > 0.08
    assert assign_splits(items, seed=1) == sp                   # deterministic
    by_video = assign_splits(items, seed=1, by="video")
    vids = {}
    for stem, s in by_video.items():
        vids.setdefault(group_key(stem, "video"), set()).add(s)
    assert all(len(v) == 1 for v in vids.values())


def test_dhash_dedup():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (576, 720, 3)).astype(np.uint8)
    a[:, :, :] = np.linspace(0, 255, 720)[None, :, None] + rng.integers(0, 40, (576, 720, 3))
    b = a.copy()
    b[:40] = 255                                                 # OSD rows changed (clock) -> same road hash
    c = np.ascontiguousarray(a[:, ::-1])                         # different scene
    ha, hb, hc = dhash(a), dhash(b), dhash(c)
    assert ha.shape == (256,) and hamming(ha, hb) == 0 and hamming(ha, hc) > 100
    d = Deduper(max_dist=24)
    assert d.check(ha)[0] is True and d.check(hb)[0] is False and d.check(hc)[0] is True
    assert area_resize(np.arange(16).reshape(4, 4), 2, 2).tolist() == [[2.5, 4.5], [10.5, 12.5]]


def _frames_csv(work, stems):
    (work / "frames").mkdir(parents=True)
    rows = ["stem,file,video_id,video,source_path,kind,seg,t,frame,width,height,lat,lon,speed,zone_score,hash_dist"]
    for s in stems:
        (work / "frames" / f"{s}.jpg").write_bytes(b"jpg")
        d = parse_stem(s)
        rows.append(f"{s},{s}.jpg,{d['video']},v.mp4,/v.mp4,{'zone' if d['kind'] == 'z' else 'negative'},"
                    f"{d['seg']},{d['t']},1,720,576,5.1,10.2,20,,")
    (work / "frames" / "frames.csv").write_text("\n".join(rows) + "\n")


def test_export_from_ls_json(tmp_path):
    stems = [frame_stem("vid-a1", "z", z, t) for z in (1, 2, 3, 4) for t in (1.0, 2.5)] + \
            [frame_stem("vid-a1", "n", 1, 9.0)]
    _frames_csv(tmp_path, stems)
    tasks = []
    for i, s in enumerate(stems):
        t = {"id": i, "data": {"image": f"/data/local-files/?d=frames/{s}.jpg"}, "annotations": []}
        if i < len(stems) - 2:
            t["annotations"] = [
                {"id": 1, "was_cancelled": False, "updated_at": "2026-10-01", "result": [
                    {"type": "rectanglelabels", "from_name": "label",
                     "value": {"x": 10, "y": 50, "width": 20, "height": 25, "rectanglelabels": ["pothole"]}},
                    {"type": "choices", "from_name": "road_condition", "value": {"choices": ["degraded"]}}]},
                {"id": 2, "was_cancelled": True, "result": []}]
        elif i == len(stems) - 1:   # negative reviewed: no box
            t["annotations"] = [{"id": 3, "result": [{"type": "choices", "from_name": "road_condition",
                                                       "value": {"choices": ["good"]}}]}]
        tasks.append(t)
    src = tmp_path / "export.json"
    src.write_text(json.dumps(tasks))
    st = ls_export.run(tmp_path, src, tmp_path / "ds", seed=0)
    assert st["parse"]["annotated"] == len(stems) - 1 and st["parse"]["unannotated"] == 1
    assert st["images"] == len(stems) - 1
    man = (tmp_path / "ds" / "manifest.csv").read_text().splitlines()
    assert "road_condition" in man[0] and any(",good," in m for m in man)
    lab = list((tmp_path / "ds").glob("*/labels/*__z001__t00001000.txt"))[0]
    assert lab.read_text() == "0 0.200000 0.625000 0.200000 0.250000\n"
    neg = list((tmp_path / "ds").glob("*/labels/*__n001__*.txt"))[0]
    assert neg.read_text() == ""
    # both frames of a zone in the same split
    for z in (1, 2, 3):
        dirs = {p.parent.parent.name for p in (tmp_path / "ds").glob(f"*/images/*__z00{z}__*.jpg")}
        assert len(dirs) <= 1
    assert "train: train/images" in (tmp_path / "ds" / "data.yaml").read_text()


def test_export_from_ls_yolo_zip(tmp_path):
    stems = [frame_stem("vid-b2", "z", 1, 3.0), frame_stem("vid-b2", "z", 2, 4.0)]
    _frames_csv(tmp_path, stems)
    z = tmp_path / "yolo.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("classes.txt", "pothole\n")
        f.writestr(f"labels/{stems[0]}.txt", "0 0.5 0.6 0.1 0.1\n")
        f.writestr(f"labels/a1b2c3d4-{stems[1]}.txt", "")          # prefixed name, reviewed negative
        f.writestr("labels/unknown.txt", "0 0.5 0.5 0.1 0.1\n")
    st = ls_export.run(tmp_path, z, tmp_path / "ds")
    assert st["images"] == 2 and st["parse"]["unmatched"] == ["labels/unknown.txt"]
    assert ls_export.stem_from_image_url("/data/upload/3/ab12cd34-x.jpg") == "ab12cd34-x"
    assert ls_export.stem_from_image_url("/data/local-files/?d=frames%2Fy.jpg") == "y"


def test_platform_rows():
    s = rows_to_samples([{"detection_id": "d1", "label": "pothole", "crop_url": "/media/crops/a.jpg"},
                         {"detection_id": "d2", "label": "crack", "crop_url": "http://x/b.jpg"}],
                        [{"id": "d3", "crop_url": "/media/crops/c.jpg", "rejection_code": "shadow"},
                         {"id": "d4", "crop_url": None}], "http://api:8080/")
    assert [(x["id"], x["label"], x["source"]) for x in s] == [("d1", "pothole", "validated"),
                                                               ("d2", "not_pothole", "validated"),
                                                               ("d3", "not_pothole", "rejected")]
    assert s[0]["crop_url"] == "http://api:8080/media/crops/a.jpg"
    assert abs_url("http://a", None) is None


# ── platform-pull / platform-push (live training data of the VIASafe API) ─────

def test_platform_frame_rows_tasks_and_review_boxes():
    from potholeds.common.paths import parse_stem
    from potholeds.export.platform_pull import frame_row, label_config, review_boxes, task_for

    f = {"frame_key": "td_clip60-fa79181b__z002__t00151200", "group_key": "td_clip60-fa79181b__z002",
         "job_id": "fa79181b-x", "video_time_s": 151.2, "frame_number": 3780, "image_width": 720,
         "image_height": 576, "n_boxes": 1, "review_status": "needs_box_review",
         "labels": [{"class_index": 0, "class_name": "pothole", "cx": 0.5, "cy": 0.8, "w": 0.2, "h": 0.1}]}
    row = frame_row(f, "pothole", [{"latitude": 5.1, "longitude": 10.2}])
    assert row["path"] == "platform/pothole/images/td_clip60-fa79181b__z002__t00151200.jpg"
    assert (row["lat"], row["lon"]) == (5.1, 10.2)
    assert parse_stem(row["stem"])["group"] == f["group_key"]           # kit split group = platform group
    t = task_for(f, "pothole", ["pothole"], [{"decision": "corrected", "decided_by": "human"}])
    assert t["data"]["image"] == "/data/local-files/?d=platform/pothole/images/td_clip60-fa79181b__z002__t00151200.jpg"
    v = t["predictions"][0]["result"][0]["value"]
    assert (v["x"], v["y"], v["width"], v["height"], v["rectanglelabels"]) == (40.0, 75.0, 20.0, 10.0, ["pothole"])
    assert '<Label value="traffic_light"' in label_config(["traffic_sign", "traffic_light"])
    assert review_boxes({"boxes": [(0.5, 0.5, 0.1, 0.1)], "classes": [1]}, ["traffic_sign", "traffic_light"]) == \
        [{"class_name": "traffic_light", "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1}]


def test_export_platform_frames_multiclass(tmp_path):
    from potholeds.common.io import write_csv

    stem = "vid-1a2b3c4d__z000__t00003508"
    d = tmp_path / "platform" / "traffic_sign"
    (d / "images").mkdir(parents=True)
    (d / "images" / f"{stem}.jpg").write_bytes(b"jpg")
    write_csv(d / "frames.csv", [{"stem": stem, "file": f"{stem}.jpg", "path": f"platform/traffic_sign/images/{stem}.jpg",
                                  "video": "job", "t": 3.5, "kind": "platform", "lat": "", "lon": ""}])
    tasks = [{"id": 1, "data": {"stem": stem, "image": "x"}, "annotations": [{"id": 1, "result": [
        {"type": "rectanglelabels", "from_name": "label",
         "value": {"x": 10, "y": 10, "width": 10, "height": 10, "rectanglelabels": ["traffic_light"]}},
        {"type": "rectanglelabels", "from_name": "label",
         "value": {"x": 50, "y": 10, "width": 10, "height": 10, "rectanglelabels": ["traffic_sign"]}}]}]}]
    src = tmp_path / "ls.json"
    src.write_text(json.dumps(tasks))
    st = ls_export.run(tmp_path, src, tmp_path / "ds", det_type="traffic_sign", classes=["traffic_sign", "traffic_light"])
    assert st["images"] == 1
    lab = list((tmp_path / "ds").glob("*/labels/*.txt"))[0].read_text().splitlines()
    assert [ln.split()[0] for ln in lab] == ["1", "0"]
    assert "1: traffic_light" in (tmp_path / "ds" / "data.yaml").read_text()
