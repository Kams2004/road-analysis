import numpy as np

from signs.evaluation import calibrate as ec

NAMES = ["keep_left", "keep_right", "not_a_sign", "stop", "traffic_light", "unknown_sign"]


def synth(n_gt=400, n_fp=600, seed=0):
    rng = np.random.default_rng(seed)
    det = np.r_[rng.beta(5, 2, n_gt), rng.beta(2, 4, n_fp)]
    tp = np.r_[np.ones(n_gt, bool), np.zeros(n_fp, bool)]
    gid = np.r_[np.arange(n_gt), -np.ones(n_fp, int)]
    return det, tp, gid, n_gt + 50


def synth_cls(n=3000, seed=0):
    """Probabilities: mostly right and confident, some confusions keep_left <-> keep_right, low-conf noise."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, len(NAMES), n)
    P = rng.dirichlet(np.ones(len(NAMES)) * 0.3, n)
    good = rng.random(n) < 0.85
    P[good, y[good]] += rng.uniform(1.0, 6.0, good.sum())
    swap = (~good) & np.isin(y, [0, 1]) & (rng.random(n) < 0.5)
    P[swap, 1 - y[swap]] += 3.0
    return P / P.sum(1, keepdims=True), y


def test_accept_threshold_reaches_target():
    det, tp, gid, total = synth()
    thr, info = ec.choose_accept_threshold(det, tp, 0.95, 20)
    if info["reachable"]:
        p, r, n = ec.precision_recall(det, tp, gid, total, thr)
        assert p >= 0.95 and n >= 20


def test_accept_unreachable_and_ties():
    assert ec.choose_accept_threshold([0.9, 0.8, 0.7], [False, True, True], 0.95, 1)[0] == ec.UNREACHABLE
    assert ec.choose_accept_threshold([0.9, 0.9, 0.5], [True, False, True], 0.95, 1)[0] == ec.UNREACHABLE


def test_reject_threshold_recall_loss():
    det, tp, gid, total = synth()
    thr, info = ec.choose_reject_threshold(det, tp, gid, total, 0.02)
    assert info["recall_loss"] <= 0.02 + 1e-9


def test_reject_threshold_string_ids():
    thr, info = ec.choose_reject_threshold([0.9, 0.5, 0.2], [True, True, False],
                                           np.array(["a:0", "b:0", "a:-1"], dtype=object), 2, 0.0)
    assert thr == 0.5 and info["recall_loss"] == 0


def test_match_predictions():
    pred = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], float)
    tp, gid = ec.match_predictions(pred, np.array([0.5, 0.9, 0.8]), np.array([[0, 0, 10, 10]], float), 0.5)
    assert tp.tolist() == [False, True, False] and gid.tolist() == [-1, 0, -1]


def test_classifier_per_class_thresholds():
    P, y = synth_cls()
    cal = ec.calibrate_classifier(P, y, NAMES, 0.95, 0.02, 20, 10)
    top1, p = P.argmax(1), P.max(1)
    for ci, c in enumerate(NAMES):
        if c == "not_a_sign":
            assert c not in cal["per_class"]
            continue
        thr = cal["per_class"][c]["auto_accept"]
        sel = (top1 == ci) & (P[:, ci] >= thr)
        if thr < 1.0:
            assert (y[sel] == ci).mean() >= 0.95 and sel.sum() >= 10       # per-class precision guarantee
    # unknown fallback loses <= 2 points of the correct predictions
    nr = top1 != NAMES.index("not_a_sign")
    correct = (top1 == y) & nr
    lost = correct & (p < cal["auto_reject"])
    assert lost.sum() / nr.sum() <= 0.02 + 1e-9
    assert cal["auto_reject"] <= cal["auto_accept"]
    # not_a_sign auto-reject threshold reaches the precision target
    ri = NAMES.index("not_a_sign")
    r = cal["reject_class_threshold"]
    sel = (top1 == ri) & (p >= r)
    assert r == 1.0 or (y[sel] == ri).mean() >= 0.95
    assert cal["reject_class"] == "not_a_sign" and "unknown_sign" in cal["fallback_rule"]
    assert 0 <= cal["reject_class_info"]["signs_auto_rejected_rate"] <= 0.05


def test_classifier_calibration_empty():
    cal = ec.calibrate_classifier(np.zeros((0, len(NAMES))), np.zeros(0, int), NAMES, 0.95, 0.02, 20, 10)
    assert cal["auto_accept"] == 1.0 and all(v["auto_accept"] == 1.0 for v in cal["per_class"].values())


def test_detector_calibration_per_class():
    det, tp, gid, total = synth()
    cls = np.array(["traffic_sign"] * 700 + ["traffic_light"] * 300, dtype=object)
    cands = {"det_cls": cls, "det": det, "tp": tp, "gid": gid}
    totals = {"traffic_sign": 300, "traffic_light": 150}
    cal = ec.calibrate_detector(cands, totals, ["traffic_sign", "traffic_light"], 0.95, 0.02, 20)
    for n in ("traffic_sign", "traffic_light"):
        pc = cal["per_class"][n]
        assert pc["reject_info"]["recall_loss"] <= 0.02 + 1e-9
        assert 0 <= pc["auto_reject"] <= 1 and 0 <= pc["auto_accept"] <= 1
    assert cal["target_precision"] == 0.95


def test_two_stage_metrics_and_fp_report():
    from signs.detection.evaluate import fp_by_category

    cands = {"det_cls": ["traffic_sign", "traffic_sign", "traffic_light", "traffic_sign"],
             "det": [0.9, 0.8, 0.7, 0.6], "tp": [True, False, True, False], "gid": [0, -1, 0, -1],
             "code": ["stop", "not_a_sign", "traffic_light", "keep_left"], "p": [0.99, 0.99, 0.9, 0.5],
             "fp_cat": ["", "Vehicle registration plate", "", "Person"]}
    det_thr = {"auto_accept": 0.5, "auto_reject": 0.1, "per_class": {}}
    cls_thr = {"auto_accept": 0.8, "auto_reject": 0.3, "reject_class": "not_a_sign", "reject_class_threshold": 0.9,
               "per_class": {"keep_left": {"auto_accept": 0.95}}}
    m, dec = ec.two_stage_metrics(cands, 2, det_thr, cls_thr, "automatic", "unknown_sign", "traffic_light")
    assert dec.tolist() == ["auto_accept", "auto_reject", "auto_accept", "review"]
    assert m["auto_accept_precision"] == 1.0 and m["recall_loss"] == 0
    fps = fp_by_category(cands, {"automatic": dec}, {"traffic_sign": 0.1, "traffic_light": 0.1})
    assert fps["Vehicle registration plate"] == {"detector_fp": 1, "after_classifier": 0, "auto_accepted": 0}
    assert fps["Person"] == {"detector_fp": 1, "after_classifier": 1, "auto_accepted": 0}
