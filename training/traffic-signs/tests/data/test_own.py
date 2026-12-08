"""Own data reader: split by video, one record per distinct sign, only human rejections as counter-examples."""
from pathlib import Path

from signs.data import own
from signs.data.synthetic import make_own


def test_video_slug_ignores_job_and_minute():
    assert own.video_slug("TEMCM162_ch2_20261102094-f59d5890__z037") == "TEMCM162_ch2_20261102094"
    assert own.video_slug("LT_183_GO_3-58b6db8d__z000") == own.video_slug("LT_183_GO_3-0a1b2c3d__z011")
    assert own.video_slug(None) == "unknown"


def test_assign_splits_shares_signs_and_frames():
    w = {f"v{i}": float(i % 4) for i in range(40)}                 # a quarter of the videos have no sign
    sp = own.assign_splits(w, secondary={v: 10.0 for v in w})
    assert set(sp.values()) == {"train", "val", "test"}
    tot = sum(w.values())
    share = {s: sum(x for v, x in w.items() if sp[v] == s) / tot for s in ("train", "val", "test")}
    assert abs(share["train"] - 0.70) < 0.05 and abs(share["test"] - 0.18) < 0.05
    none = [v for v, x in w.items() if x == 0]
    assert {sp[v] for v in none} == {"train", "val", "test"}
    assert sp == own.assign_splits(w, secondary={v: 10.0 for v in w})            # deterministic


def test_records_from_an_export(tmp_path: Path):
    data = own.load(make_own(tmp_path / "own"))
    assert len(data["frames"]) == 24 and len(data["crops"]) == 24
    sp = own.splits(data)
    items = own.frame_items(data, sp)
    assert sum(1 for i in items if i["role"] == "pos") == 12
    one = next(i for i in items if i["boxes"])
    assert one["uid"].startswith("own_") and 0 <= one["boxes"][0]["xyxy"][0] < one["boxes"][0]["xyxy"][2] <= 1
    assert {i["subset"] for i in items if i["video"] == one["video"]} == {one["subset"]}     # a video = one split
    recs, rep = own.crop_records(data, sp, {"stop", "speed_limit_90"}, "unknown_sign", "not_a_sign")
    assert sum(r["code"] == "stop" for r in recs) == 6 and sum(r["code"] == "speed_limit_90" for r in recs) == 6
    assert sum(r["code"] == "not_a_sign" for r in recs) == 12 and rep["not_a_sign"] == {"billboard": 12}
    recs2, rep2 = own.crop_records(data, sp, {"stop"}, "unknown_sign", "not_a_sign")          # a code not in the taxonomy
    assert rep2["unknown_codes"] == {"speed_limit_90": 6} and all(r["code"] != "speed_limit_90" for r in recs2)
    assert set(own.background_frames(data, sp)) <= {"train", "val", "test"}


def test_drop_not_a_sign_duplicates_and_automatic_rejections(tmp_path: Path):
    data = own.load(make_own(tmp_path / "own"))
    a, b, c = data["crops"][0], data["crops"][1], data["crops"][2]
    data["labels"][a["id"]] = "not_a_sign"            # validated by mistake -> counter-example
    data["labels"][b["id"]] = "drop"                  # nothing recognisable -> not used at all
    c["decided_by"] = "system"                        # an automatic rejection nobody checked
    twin = {**data["crops"][3], "id": "test_twin", "instance": "test"}       # the same object reviewed twice
    data["crops"].append(twin)
    recs, rep = own.crop_records(data, own.splits(data), {"stop", "speed_limit_90"}, "unknown_sign", "not_a_sign")
    by = {r["uid"]: r for r in recs}
    assert by[f"own_{a['id']}"]["code"] == "not_a_sign" and f"own_{b['id']}" not in by
    assert f"own_{c['id']}" not in by and rep["skipped_automatic_rejections"] == 1
    assert ("own_test_twin" in by) != (f"own_{data['crops'][3]['id']}" in by) and rep["left_out"] == 1


def test_pinned_videos_keep_their_split_when_data_is_added(tmp_path: Path):
    w = {f"v{i}": float(1 + i % 5) for i in range(30)}
    first = own.assign_splits(w)
    more = {**w, **{f"n{i}": float(1 + i % 3) for i in range(12)}}
    again = own.assign_splits(more, pinned=first)
    assert all(again[v] == first[v] for v in first)                      # nothing already used moves
    assert {again[f"n{i}"] for i in range(12)} == {"train", "val", "test"}   # the new videos are shared out
    assert own.assign_splits(more) != again                              # without the pin they would have moved
    d = make_own(tmp_path / "own")
    sp = own.pin_splits(d)
    assert own.load(d)["pinned"] == sp and own.splits(own.load(d)) == sp
