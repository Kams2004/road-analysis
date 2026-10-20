import pytest

from signs.evaluation.policy import decide

DET = {"auto_accept": 0.8, "auto_reject": 0.1,
       "per_class": {"traffic_sign": {"auto_accept": 0.7, "auto_reject": 0.15},
                     "traffic_light": {"auto_accept": 0.6, "auto_reject": 0.2}}}
CLS = {"auto_accept": 0.9, "auto_reject": 0.4, "reject_class": "not_a_sign", "reject_class_threshold": 0.85,
       "per_class": {"stop": {"auto_accept": 0.6}, "keep_left": {"auto_accept": 1.0}}}


@pytest.mark.parametrize("args,decision,code", [
    (("traffic_sign", 0.12, "stop", 0.99), "auto_reject", None),             # below detector per-class reject
    (("traffic_light", 0.18, "traffic_light", 0.99), "auto_reject", None),
    (("traffic_sign", 0.5, "not_a_sign", 0.9), "auto_reject", "not_a_sign"),  # plate / person / tree ...
    (("traffic_sign", 0.5, "not_a_sign", 0.7), "review", "unknown_sign"),
    (("traffic_sign", 0.5, "stop", 0.3), "review", "unknown_sign"),          # unknown fallback
    (("traffic_sign", 0.5, "unknown_sign", 0.99), "review", "unknown_sign"),
    (("traffic_sign", 0.5, "stop", 0.65), "auto_accept", "stop"),            # per-class threshold 0.6
    (("traffic_sign", 0.5, "speed_limit_50", 0.85), "review", "speed_limit_50"),  # global 0.9
    (("traffic_sign", 0.5, "keep_left", 0.999), "review", "keep_left"),      # 1.0 = never auto-accept
    (("traffic_sign", 0.9, "traffic_light", 0.99), "review", "traffic_light"),  # disagreement
    (("traffic_light", 0.9, "traffic_light", 0.95), "auto_accept", "traffic_light"),
])
def test_automatic(args, decision, code):
    d = decide(*args, DET, CLS)
    assert (d["decision"], d["code"]) == (decision, code)


def test_assisted_needs_detector_confidence():
    assert decide("traffic_sign", 0.5, "stop", 0.99, DET, CLS, "assisted")["decision"] == "review"
    assert decide("traffic_sign", 0.75, "stop", 0.99, DET, CLS, "assisted")["decision"] == "auto_accept"


def test_detector_only():
    assert decide("traffic_light", 0.65, None, None, DET, None) == {"decision": "auto_accept",
                                                                    "code": "traffic_light", "reason": "detector only"}
    assert decide("traffic_sign", 0.5, None, None, DET, None)["code"] == "unknown_sign"


def test_bad_mode():
    with pytest.raises(ValueError):
        decide("traffic_sign", 0.5, "stop", 0.9, DET, CLS, "yolo")
