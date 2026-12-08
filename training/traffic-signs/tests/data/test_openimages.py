import functools
import http.server
import json
import random
import threading

import pytest

from signs.data import openimages as oi
from signs.data.synthetic import MIDS, make_openimages_source

NEG = ["Person", "Motorcycle", "Vehicle registration plate", "Tree", "Street light", "Billboard"]
TARGETS = {"Traffic sign": MIDS["Traffic sign"], "Stop sign": MIDS["Stop sign"], "Traffic light": MIDS["Traffic light"]}


def write_csv(p, rows):
    p.write_text("ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,"
                 "IsDepiction,IsInside\n" + "".join(",".join(map(str, r)) + "\n" for r in rows))


def test_resolve_mids(tmp_path):
    src = make_openimages_source(tmp_path / "oi", n={"train": 2})
    m = oi.resolve_mids(src / "csv" / "class-descriptions-boxable.csv", ["Traffic sign", "Traffic light", "Stop sign"])
    assert m == {"Traffic sign": "/m/01mqdt", "Traffic light": "/m/015qff", "Stop sign": "/m/02pv19"}
    with pytest.raises(ValueError, match="Traffic signal"):
        oi.resolve_mids(src / "csv" / "class-descriptions-boxable.csv", ["Traffic signal"])


def test_filter_and_select(tmp_path):
    p = tmp_path / "b.csv"
    rows = [
        ["img_stop", "x", MIDS["Stop sign"], 1, 0.1, 0.2, 0.1, 0.2, 0, 0, 0, 0, 0],
        ["img_sign", "x", MIDS["Traffic sign"], 1, 0.1, 0.2, 0.1, 0.2, 0, 0, 0, 0, 0],
        ["img_sign", "x", MIDS["Person"], 1, 0.5, 0.6, 0.5, 0.9, 0, 0, 0, 0, 0],
        ["img_light", "x", MIDS["Traffic light"], 1, 0.1, 0.15, 0.1, 0.3, 0, 0, 0, 0, 0],
        ["img_group", "x", MIDS["Traffic sign"], 1, 0.1, 0.9, 0.1, 0.9, 0, 0, 1, 0, 0],
        ["img_group", "x", MIDS["Person"], 1, 0.1, 0.2, 0.1, 0.2, 0, 0, 0, 0, 0],
        ["neg_plate", "x", MIDS["Vehicle registration plate"], 1, 0.1, 0.2, 0.1, 0.15, 0, 0, 0, 0, 0],
        ["neg_tree", "x", MIDS["Tree"], 1, 0.1, 0.4, 0.1, 0.6, 0, 0, 0, 0, 0],
        ["neg_person", "x", MIDS["Person"], 1, 0.1, 0.4, 0.1, 0.6, 0, 0, 0, 0, 0],
        ["other", "x", MIDS["Accordion"], 1, 0.1, 0.4, 0.1, 0.6, 0, 0, 0, 0, 0],
    ]
    write_csv(p, rows)
    nmids = {n: MIDS[n] for n in NEG}
    targets, presence = oi.filter_pass1(p, TARGETS, nmids)
    assert set(targets) == {"img_stop", "img_sign", "img_light", "img_group"}
    assert targets["img_group"][0]["group"] == 1
    assert "other" not in presence and "neg_plate" in presence
    src = {"classes": {"Traffic sign": "traffic_sign", "Stop sign": "traffic_sign", "Traffic light": "traffic_light"},
           "max_images": {"train": 10}, "negative_fraction": 0.5, "group_of_policy": "drop_image"}
    items = oi.select_images(targets, presence, NEG, src, "train", random.Random(0))
    pos = [i["id"] for i in items if i["role"] == "pos"]
    neg = [i["id"] for i in items if i["role"] == "neg"]
    assert sorted(pos) == ["img_light", "img_sign", "img_stop"]  # group-of image dropped
    # hard negatives never contain a sign box (img_group / img_sign have people but are excluded)
    assert len(neg) == 3 and set(neg) == {"neg_plate", "neg_tree", "neg_person"}
    objs = oi.collect_objects(p, set(pos) | set(neg), nmids)
    assert objs["img_sign"][0]["label"] == "Person" and objs["neg_plate"][0]["label"] == "Vehicle registration plate"
    # cap + round robin keeps the rare stop sign
    src["max_images"]["train"] = 1
    items = oi.select_images(targets, presence, NEG, src, "train", random.Random(0))
    assert [i["id"] for i in items if i["role"] == "pos"] == ["img_stop"]
    src["group_of_policy"] = "keep"
    items = oi.select_images(targets, presence, NEG, {**src, "max_images": {"train": 10}}, "train", random.Random(0))
    assert "img_group" in [i["id"] for i in items]


def test_negative_round_robin_rarest_first():
    presence = {f"p{i}": 1 for i in range(20)}             # 20 images with Person only
    presence.update({"plate1": 4, "plate2": 4})            # bit 2 -> 3rd negative class (plate)
    targets = {f"s{i}": [{"label": "Traffic sign", "xyxy": [0, 0, .1, .1], "group": 0, "depiction": 0}]
               for i in range(8)}
    src = {"classes": {"Traffic sign": "traffic_sign"}, "max_images": {}, "negative_fraction": 0.2}
    items = oi.select_images(targets, presence, NEG, src, "train", random.Random(1))
    neg = [i["id"] for i in items if i["role"] == "neg"]
    # n_neg = round(8 * 0.2 / 0.8) = 2: the rare plate category is served first, then a person image
    assert len(neg) == 2
    assert sum(n.startswith("plate") for n in neg) == 1 and sum(not n.startswith("plate") for n in neg) == 1


@pytest.fixture
def server(tmp_path):
    src = make_openimages_source(tmp_path / "srv" / "oi", n={"train": 10, "validation": 4, "test": 4})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(
        type("Q", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None}),
        directory=str(tmp_path / "srv")))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", src
    srv.shutdown()


def test_download_stage_end_to_end(cfg, notifier, server, capsys):
    url, _ = server
    s = cfg["sources"]["openimages"]
    s.update(class_descriptions_url=f"{url}/oi/csv/class-descriptions-boxable.csv",
             bbox_csv={"train": f"{url}/oi/csv/oidv6-train-annotations-bbox.csv",
                       "validation": f"{url}/oi/csv/validation-annotations-bbox.csv",
                       "test": f"{url}/oi/csv/test-annotations-bbox.csv"},
             image_url=url + "/oi/{subset}/{image_id}.jpg", max_failed_fraction=0.2)
    cfg["resources"]["download_threads"] = 2
    cfg["download"]["image_retries"] = 1
    info = oi.download(cfg, "openimages", s, notifier)
    assert info["failed"] == 1  # trmissing0000000 -> 404, not retried forever
    assert "Open Images MIDs: Traffic sign=/m/01mqdt" in capsys.readouterr().out
    raw = oi.path(cfg, "raw_dir") / "openimages"
    sel = [json.loads(ln) for ln in (raw / "selection_train.jsonl").read_text().splitlines()]
    assert any(i["role"] == "neg" for i in sel) and all("objects" in i for i in sel)
    assert not any("group" in i["id"] for i in sel)
    assert len(list((raw / "images" / "train").glob("*.jpg"))) == len(sel) - 1
    assert any("openimages subset ready" in s for s, _ in notifier.sent)
    assert oi.download(cfg, "openimages", s, notifier)["status"] == "cached"  # idempotent
