import numpy as np

from pothole.evaluation import calibration as ec
from pothole.evaluation.policy import decide_many


def synth(n_gt=400, n_fp=600, seed=0):
    rng = np.random.default_rng(seed)
    det = np.r_[rng.beta(5, 2, n_gt), rng.beta(2, 4, n_fp)]
    cls = np.r_[rng.beta(8, 1.5, n_gt), rng.beta(1.5, 6, n_fp)]
    tp = np.r_[np.ones(n_gt, bool), np.zeros(n_fp, bool)]
    gid = np.r_[np.arange(n_gt), -np.ones(n_fp, int)]
    return {"det": det, "cls": cls, "tp": tp, "gid": gid}, n_gt + 50  # 50 GT never detected


def test_accept_threshold_reaches_target():
    c, total = synth()
    thr, info = ec.choose_accept_threshold(c["cls"], c["tp"], 0.95, 20)
    assert info["reachable"]
    p, r, n = ec.precision_recall(c["cls"], c["tp"], c["gid"], total, thr)
    assert p >= 0.95 and n >= 20
    # every higher threshold also satisfies the target (monotone envelope)
    for t in np.unique(c["cls"][c["cls"] >= thr]):
        assert ec.precision_recall(c["cls"], c["tp"], c["gid"], total, t)[0] >= 0.95 or \
            ec.precision_recall(c["cls"], c["tp"], c["gid"], total, t)[2] < 20


def test_accept_unreachable():
    thr, info = ec.choose_accept_threshold([0.9, 0.8, 0.7], [False, True, True], 0.95, 1)
    assert thr == ec.UNREACHABLE and not info["reachable"]


def test_accept_ties():
    thr, info = ec.choose_accept_threshold([0.9, 0.9, 0.5], [True, False, True], 0.95, 1)
    assert thr == ec.UNREACHABLE  # cannot separate the tie at 0.9


def test_reject_threshold_recall_loss():
    c, total = synth()
    thr, info = ec.choose_reject_threshold(c["cls"], c["tp"], c["gid"], total, 0.02)
    assert info["recall_loss"] <= 0.02 + 1e-9
    # a slightly higher threshold would exceed the budget (it is the largest admissible)
    higher = np.sort(c["cls"][c["tp"] & (c["cls"] > thr)])[:1]
    if len(higher):
        base = ec.precision_recall(c["cls"], c["tp"], c["gid"], total, -1)[1]
        r2 = ec.precision_recall(c["cls"], c["tp"], c["gid"], total, higher[0] + 1e-9)[1]
        assert base - r2 > 0.02


def test_full_calibration_guarantees():
    c, total = synth()
    cal = ec.calibrate(c, total, 0.95, 0.02, 20)
    comb = cal["combined"]
    assert comb["auto_accept_precision"] >= 0.95
    assert comb["recall_loss"] <= 0.02 + 1e-9
    assert cal["cls"]["auto_reject"] <= cal["cls"]["auto_accept"]
    assert abs(comb["share_auto_accept"] + comb["share_review"] + comb["share_auto_reject"] - 1) < 1e-3
    # thresholds are applied with the backend's inclusive reject (<=): recompute independently
    dec = decide_many(c["det"], c["cls"], cal["det"], cal["cls"], "automatic")
    kept = {int(g) for g, t, d in zip(c["gid"], c["tp"], dec) if t and d != "auto_reject"}
    base = len({int(g) for g in c["gid"][c["tp"]]}) / total
    assert base - len(kept) / total <= 0.02 + 1e-9
    assert cal["combined_assisted"]["auto_accept_precision"] >= 0.95


def test_calibration_empty_candidates():
    cal = ec.calibrate({"det": [], "cls": [], "tp": [], "gid": []}, 10, 0.95, 0.02, 20)
    assert cal["cls"]["auto_accept"] == ec.UNREACHABLE and cal["combined"]["candidates"] == 0


def test_pr_grid_shape():
    c, total = synth()
    g = ec.pr_grid(c, total)
    assert len(g) == 24 and all(0 <= r["precision"] <= 1 for r in g)
