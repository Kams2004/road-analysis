"""Own-video figures: signs named right, rejected objects still called a sign, signs found / false boxes."""
import numpy as np

from signs.evaluation.own_domain import classifier_on_own, detector_on_own

NAMES = ["not_a_sign", "speed_limit_90", "stop", "unknown_sign"]


def test_classifier_on_own_counts_only_own_crops():
    files = ["/t/stop/a.jpg", "/t/speed_limit_90/b.jpg", "/t/not_a_sign/c.jpg", "/t/not_a_sign/d.jpg", "/t/stop/gtsrb.jpg",
             "/t/unknown_sign/e.jpg"]
    kinds = {"a.jpg": "own", "b.jpg": "own", "c.jpg": "own", "d.jpg": "own", "gtsrb.jpg": "gtsrb", "e.jpg": "own"}
    y = np.array([2, 1, 0, 0, 2, 3])
    P = np.eye(4)[[2, 2, 0, 1, 0, 0]]                    # a right, b called stop, c right, d called a sign, e not a sign
    r = classifier_on_own(files, y, ["validated", "validated", "billboard", "billboard", "", "validated"], P, NAMES,
                          kinds, "not_a_sign", "unknown_sign")
    assert (r["signs"], r["signs_named_right"], r["signs_named_right_rate"]) == (2, 1, 0.5)
    assert r["wrong"] == {"speed_limit_90 -> stop": 1} and r["per_class"] == {"speed_limit_90": "0/1", "stop": "1/1"}
    assert (r["rejected_by_validators"], r["rejected_still_called_a_sign"]) == (2, 1)
    assert r["rejected_by_reason"] == {"billboard": "1/2"} and r["unlisted_called_not_a_sign"] == 1


def test_classifier_in_service_with_fewer_classes():
    files, kinds = ["/t/speed_limit_90/b.jpg"], {"b.jpg": "own"}
    r = classifier_on_own(files, np.array([1]), ["validated"], np.array([[0.1, 0.9]]), NAMES, kinds, "not_a_sign",
                          "unknown_sign", model_names=["not_a_sign", "speed_limit_80"])
    assert r["signs_named_right"] == 0 and r["wrong"] == {"speed_limit_90 -> speed_limit_80": 1}
    assert classifier_on_own([], np.array([]), [], np.zeros((0, 4)), NAMES, {}, "not_a_sign", "unknown_sign") == {"n": 0}


def test_detector_on_own():
    cands = {"image": ["own_a", "own_a", "own_a", "own_b", "oi_x"], "det": [0.9, 0.3, 0.6, 0.2, 0.9],
             "tp": [True, True, False, False, True], "det_cls": ["traffic_sign"] * 5, "gid": [0, 1, -1, -1, 5],
             "fp_cat": ["", "", "other", "class_confusion_or_duplicate", ""]}
    dec = np.array(["auto_accept", "review", "auto_reject", "review", "auto_accept"], dtype=object)
    r = detector_on_own(cands, {"own_a": 3, "own_b": 0}, dec)
    assert r["images"] == 2 and r["true_boxes"] == 3
    assert r["conf>=0.25"] == {"signs_found": 2, "found_rate": 0.6667, "false_boxes": 1, "false_per_100_frames": 50.0}
    assert r["conf>=0.5"]["signs_found"] == 1 and r["left_after_auto_reject"]["false_boxes"] == 0
    assert r["auto_accepted"]["signs_found"] == 1 and detector_on_own(cands, {}, None) == {"images": 0}
