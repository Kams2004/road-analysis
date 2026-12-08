import pytest
import yaml

from signs.data.taxonomy import GTSRB_NUM_CLASSES, Taxonomy, load_taxonomy

REQUIRED_CODES = """speed_limit_20 speed_limit_30 speed_limit_50 speed_limit_60 speed_limit_70 speed_limit_80
speed_limit_100 speed_limit_120 end_speed_limit_80 no_overtaking no_overtaking_trucks priority_road give_way stop
no_vehicles no_trucks no_entry general_caution curve_left curve_right double_curve bumpy_road slippery_road
road_narrows_right road_works traffic_signals pedestrians children_crossing bicycles_crossing ice_snow wild_animals
end_all_restrictions turn_right_ahead turn_left_ahead ahead_only go_straight_or_right go_straight_or_left keep_right
keep_left roundabout end_no_overtaking end_no_overtaking_trucks right_of_way_next_intersection traffic_light
unknown_sign not_a_sign""".split()
FAMILIES = {"regulatory_prohibitory", "regulatory_mandatory", "warning", "priority", "information", "traffic_light"}


def test_taxonomy_valid_and_complete():
    t = load_taxonomy()
    assert t.validate() == []
    assert set(REQUIRED_CODES) <= set(t.signs)
    assert FAMILIES <= set(t.families)
    assert sorted(t.gtsrb) == list(range(GTSRB_NUM_CLASSES))
    assert len(set(t.gtsrb.values())) == GTSRB_NUM_CLASSES  # 43 distinct codes
    assert set(t.gtsrb.values()) | {"traffic_light", "unknown_sign", "not_a_sign"} <= set(REQUIRED_CODES)
    for code in t.signs:
        assert t.name(code, "fr") and t.name(code, "en")


@pytest.mark.parametrize("cid,code", [(0, "speed_limit_20"), (8, "speed_limit_120"), (13, "give_way"), (14, "stop"),
                                      (17, "no_entry"), (33, "turn_right_ahead"), (34, "turn_left_ahead"),
                                      (38, "keep_right"), (39, "keep_left"), (42, "end_no_overtaking_trucks")])
def test_gtsrb_anchor_ids(cid, code):
    assert load_taxonomy().gtsrb[cid] == code


def test_families_and_special():
    t = load_taxonomy()
    assert t.family("stop") == "priority" and t.family("curve_left") == "warning"
    assert t.family("keep_right") == "regulatory_mandatory" and t.family("traffic_light") == "traffic_light"
    assert t.family("not_a_sign") == "background"
    assert (t.unknown, t.reject, t.light) == ("unknown_sign", "not_a_sign", "traffic_light")


def test_local_folder_mapping():
    t = load_taxonomy()
    assert t.local["trafficlight"] == t.local["traffic_light"] == "traffic_light"  # merged
    assert t.local["speedlimit"] == "speed_limit_unknown"
    assert t.local["pothole"] is None and t.local["speed_bump"] is None
    assert t.local["stop"] == "stop" and t.local["crosswalk"] == "pedestrian_crossing"


def test_openimages_mappings():
    t = load_taxonomy()
    assert t.detector_classes == ["traffic_sign", "traffic_light"]
    assert t.oi_detector == {"Traffic sign": "traffic_sign", "Stop sign": "traffic_sign",
                             "Traffic light": "traffic_light"}
    assert t.oi_classifier["Stop sign"] == "stop" and t.oi_classifier["Traffic sign"] == "unknown_sign"


def test_config_detector_classes_agree(cfg):
    assert cfg["sources"]["openimages"]["classes"] == load_taxonomy().oi_detector


def test_invalid_taxonomy_detected(tmp_path):
    data = yaml.safe_load(open(load_taxonomy().source))
    data["mappings"]["gtsrb"].pop(5)
    data["mappings"]["local"]["new_folder"] = "no_such_code"
    data["signs"]["stop"]["family"] = "bogus"
    errs = Taxonomy(data).validate()
    assert any("[5]" in e for e in errs) and any("no_such_code" in e for e in errs) and any("bogus" in e for e in errs)
    p = tmp_path / "t.yaml"
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        load_taxonomy(p=p)


def test_labels_for_card():
    lab = load_taxonomy().labels(["stop", "keep_left"])
    assert lab["stop"]["fr"] == "Stop" and lab["keep_left"]["family"] == "regulatory_mandatory"
