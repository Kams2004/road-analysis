from potholeds.detect.rules import KEPT, Rules, crop_box, decide, geometry_reason
from potholeds.scan.zones import ZoneParams, clean_segments, find_zones, merge_spans, thumb_times, zone_of

W, H = 720, 576
R = Rules()


def test_road_rule():
    assert geometry_reason(100, 100, 150, 140, W, H, R) == "off_road"          # centre y = 120 < 0.45 H
    assert geometry_reason(100, 300, 150, 340, W, H, R) is None


def test_size_rules():
    assert geometry_reason(10, 400, 10 + 0.41 * W, 420, W, H, R) == "too_wide"
    assert geometry_reason(100, 300, 380, 560, W, H, R) == "too_big"           # 280x260 > 0.12 WH
    assert geometry_reason(0, 450, 200, 520, W, H, R) == "edge_wide"           # touches left edge, 0.28 W
    assert geometry_reason(0, 450, 150, 520, W, H, R) is None                  # touches edge but narrow
    assert geometry_reason(100, 300, 100, 340, W, H, R) == "empty"


def test_decide_classifier_threshold():
    assert decide(100, 300, 150, 340, W, H, 0.0738, R) == "low_p"             # <= threshold rejected (API rule)
    assert decide(100, 300, 150, 340, W, H, 0.075, R) == KEPT
    assert decide(100, 300, 150, 340, W, H, None, R) == "low_p"


def test_crop_box_padding_clipped():
    assert crop_box(100, 100, 200, 150, W, H, 0.15) == (85, 93, 215, 157)
    assert crop_box(0, 0, 100, 100, W, H, 0.15) == (0, 0, 115, 115)


def _samples(hit_times, n=120, step=1.0, p=0.6):
    return [{"t": i * step, "hits": 1 if i * step in hit_times else 0, "pmax": p if i * step in hit_times else 0,
             "psum": p if i * step in hit_times else 0, "raw": 1 if i * step in hit_times else 0,
             "lat": 5.0 + i * 1e-4, "lon": 10.0, "speed": 20} for i in range(n)]


def test_merge_spans():
    assert merge_spans([(0, 5), (8, 10), (30, 40), (4, 6)], 2) == [(0, 10), (30, 40)]
    assert merge_spans([], 1) == []


def test_find_zones_dense_vs_isolated():
    hits = {20.0, 22.0, 23.0, 25.0, 27.0,          # dense: zone
            60.0,                                   # isolated: no zone
            90.0, 91.0, 92.0, 93.0, 101.0, 102.0, 103.0}   # two dense bursts 8 s apart -> merged
    zones = find_zones(_samples(hits), ZoneParams())
    assert [(z["t_start"], z["t_end"]) for z in zones] == [(20.0, 27.0), (90.0, 103.0)]
    z = zones[0]
    assert z["hit_frames"] == 5 and z["frames"] == 8 and z["boxes"] == 5
    assert z["hit_ratio"] == round(5 / 8, 3) and z["score"] == round(5 / 8 * 0.6, 3)
    assert z["path"][0] == [10.0, 5.002] and z["lat_end"] == 5.0 + 27 * 1e-4
    assert zone_of(25.0, zones) == 1 and zone_of(60.0, zones) is None


def test_find_zones_thresholds():
    hits = {20.0, 22.0}
    assert find_zones(_samples(hits)) == []                                   # 2 hits < min_hit_frames
    assert len(find_zones(_samples(hits), ZoneParams(min_hit_frames=2, min_hit_ratio=0.1, min_zone_s=1))) == 1
    sparse = {float(t) for t in range(0, 120, 5)}                            # 1 hit / 5 s: ratio 0.2
    assert find_zones(_samples(sparse)) == []
    assert len(find_zones(_samples(sparse), ZoneParams(min_hit_ratio=0.15, min_hit_frames=2))) == 1


def test_clean_segments_exclude_zones_detections_and_parked():
    s = _samples({50.0, 51.0, 52.0, 53.0})
    for x in s:
        if 100 <= x["t"] < 110:
            x["speed"] = 0
    zones = find_zones(s)
    segs = clean_segments(s, zones, ZoneParams(clean_margin_s=8, clean_min_s=6))
    spans = [(c["t_start"], c["t_end"]) for c in segs]
    assert spans == [(0.0, 41.0), (62.0, 99.0), (110.0, 119.0)]


def test_thumb_times():
    hs = [{"t": float(t), "pmax": 0.1 * (t % 7)} for t in range(10)]
    ts = thumb_times(hs, 3)
    assert len(ts) == 3 and 6.0 in ts and ts == sorted(ts)
    assert thumb_times([], 3) == []


def test_skip_reason():
    from potholeds.scan.scanner import skip_reason

    pc = {"portrait": False, "probes": 8, "osd_frames": 8, "road_frames": 8}
    assert skip_reason(pc, osd_enabled=True) is None
    assert "portrait" in skip_reason({**pc, "portrait": True}, osd_enabled=True)
    assert "no CAMTRACK OSD" in skip_reason({**pc, "osd_frames": 1, "road_frames": 7}, osd_enabled=True)
    assert "road-like" in skip_reason({**pc, "road_frames": 1}, osd_enabled=True)
    assert skip_reason({**pc, "osd_frames": 0}, osd_enabled=False) is None        # --no-ocr: road check only
    assert skip_reason({**pc, "probes": 0}, osd_enabled=True) == "no readable frames"
