"""Pure threshold-calibration maths (no models, no I/O) - unit-tested in tests/evaluation.

Given two-stage candidates (det conf, cls P(pothole), true-positive flag, GT id) it picks the detector and
classifier auto_accept / auto_reject thresholds that reach `target_precision` while losing at most
`max_recall_loss` recall, and reports the resulting decision shares for both policy modes.
"""
from __future__ import annotations

import numpy as np

from .policy import MODES, decide_many

UNREACHABLE = 1.0
DECISION_RULE = ("automatic: det_conf<det.auto_reject -> auto_reject; cls_p<=cls.auto_reject -> auto_reject; "
                 "cls_p>=cls.auto_accept -> auto_accept; else review. assisted: accept needs det_conf>=det.auto_accept "
                 "and cls_p>=cls.auto_accept; cls reject with det_conf>=det.auto_accept -> review")


def precision_recall(scores, tp, gt_ids, total_gt: int, thr: float) -> tuple[float, float, int]:
    scores, tp, gt_ids = np.asarray(scores, float), np.asarray(tp, bool), np.asarray(gt_ids)
    sel = scores >= thr
    n = int(sel.sum())
    prec = float(tp[sel].mean()) if n else 1.0
    rec = len(set(gt_ids[sel & tp].tolist())) / total_gt if total_gt else 0.0
    return prec, rec, n


def choose_accept_threshold(scores, tp, target: float, min_support: int = 1) -> tuple[float, dict]:
    """Smallest threshold t such that every threshold >= t (with >= min_support accepted) has precision >= target.
    Returns (UNREACHABLE, info) if impossible."""
    scores, tp = np.asarray(scores, float), np.asarray(tp, bool)
    if not len(scores):
        return UNREACHABLE, {"reachable": False, "support": 0}
    order = np.argsort(-scores, kind="stable")
    s, t = scores[order], tp[order]
    ctp = np.cumsum(t)
    k = np.arange(1, len(s) + 1)
    prec = ctp / k
    # only evaluate at the last index of each tie group (threshold = that score)
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    best_k = -1
    ok_so_far = True
    for i in range(len(s)):
        if not last_of_tie[i]:
            continue
        if k[i] >= min_support and prec[i] < target:
            ok_so_far = False
        if not ok_so_far:
            break
        if k[i] >= min_support:
            best_k = i
    if best_k < 0:
        return UNREACHABLE, {"reachable": False, "support": 0}
    return float(s[best_k]), {"reachable": True, "support": int(k[best_k]), "precision": float(prec[best_k])}


def choose_reject_threshold(scores, tp, gt_ids, total_gt: int, max_loss: float,
                            baseline_recall: float | None = None) -> tuple[float, dict]:
    """Largest threshold r such that recall(score >= r) >= baseline - max_loss."""
    scores, tp, gt_ids = np.asarray(scores, float), np.asarray(tp, bool), np.asarray(gt_ids)
    if not len(scores) or not total_gt:
        return 0.0, {"recall_loss": 0.0}
    base = baseline_recall if baseline_recall is not None else precision_recall(scores, tp, gt_ids, total_gt, -1)[1]
    # best score per GT among true positives: a GT is lost when r > its best score
    best = {}
    for sc, ok, g in zip(scores, tp, gt_ids):
        if ok:
            best[int(g)] = max(best.get(int(g), -1.0), float(sc))
    gt_scores = np.sort(np.array(list(best.values())))
    allowed = int(np.floor((max_loss + 1e-12) * total_gt - (base * total_gt - len(gt_scores)) + 1e-9))
    allowed = max(0, min(allowed, len(gt_scores)))
    if allowed == 0:
        thr = float(gt_scores[0]) if len(gt_scores) else 0.0
    elif allowed >= len(gt_scores):
        thr = float(gt_scores[-1]) + 1e-6
    else:
        thr = float(gt_scores[allowed])  # lose the `allowed` lowest-scored GTs
    rec = precision_recall(scores, tp, gt_ids, total_gt, thr)[1]
    return thr, {"baseline_recall": round(base, 4), "recall": round(rec, 4), "recall_loss": round(base - rec, 4)}


def _floor4(x: float) -> float:
    return float(np.floor(x * 1e4) / 1e4)


def _ceil4(x: float) -> float:
    return float(min(UNREACHABLE, np.ceil(x * 1e4 - 1e-9) / 1e4))


def calibrate(cands: dict, total_gt: int, target: float, max_loss: float, min_support: int) -> dict:
    """cands: dict of arrays det, cls, tp, gid. Returns thresholds + combined metrics."""
    det, cls = np.asarray(cands["det"], float), np.asarray(cands["cls"], float)
    tp, gid = np.asarray(cands["tp"], bool), np.asarray(cands["gid"], int)
    base_rec = precision_recall(det, tp, gid, total_gt, -1)[1]
    det_rej, det_rej_info = choose_reject_threshold(det, tp, gid, total_gt, max_loss / 2, base_rec)
    det_rej = _floor4(min(det_rej, float(det.max()) if len(det) else 0.0))
    det_acc, det_acc_info = choose_accept_threshold(det, tp, target, min_support)
    det_acc = _ceil4(det_acc)
    keep = det >= det_rej
    rec_after_det = precision_recall(det[keep], tp[keep], gid[keep], total_gt, -1)[1]
    remaining = max(0.0, max_loss - (base_rec - rec_after_det))
    cls_rej, cls_rej_info = choose_reject_threshold(cls[keep], tp[keep], gid[keep], total_gt, remaining,
                                                    rec_after_det)
    cls_acc, cls_acc_info = choose_accept_threshold(cls[keep], tp[keep], target, min_support)
    cls_acc = _ceil4(cls_acc)
    # backend rejects on cls_p <= auto_reject: put the threshold strictly below the lowest kept score
    cls_rej = min(cls_rej, cls_acc)
    cls_rej_f = _floor4(cls_rej)
    if cls_rej_f >= cls_rej:
        cls_rej_f = round(cls_rej_f - 1e-4, 4)
    cls_rej = max(0.0, cls_rej_f)
    comb = {mode: policy_metrics(det, cls, tp, gid, total_gt, base_rec, {"auto_accept": det_acc, "auto_reject": det_rej},
                                 {"auto_accept": cls_acc, "auto_reject": cls_rej}, mode) for mode in MODES}
    return {"det": {"auto_accept": det_acc, "auto_reject": det_rej,
                    "accept_info": det_acc_info, "reject_info": det_rej_info},
            "cls": {"auto_accept": cls_acc, "auto_reject": cls_rej,
                    "accept_info": cls_acc_info, "reject_info": cls_rej_info},
            "combined": comb["automatic"], "combined_assisted": comb["assisted"], "decision_rule": DECISION_RULE}


def policy_metrics(det, cls, tp, gid, total_gt, base_rec, det_thr, cls_thr, mode) -> dict:
    dec = decide_many(det, cls, det_thr, cls_thr, mode) if len(det) else np.array([], dtype=object)
    acc = dec == "auto_accept"
    not_rej = dec != "auto_reject"
    rec_kept = len(set(gid[not_rej & tp].tolist())) / total_gt if total_gt else 0.0
    return {
        "mode": mode,
        "auto_accept_precision": round(float(tp[acc].mean()) if acc.any() else 1.0, 4),
        "auto_accept_recall": round(len(set(gid[acc & tp].tolist())) / total_gt if total_gt else 0, 4),
        "recall_after_rejects": round(rec_kept, 4),
        "baseline_recall": round(base_rec, 4),
        "recall_loss": round(base_rec - rec_kept, 4),
        "share_auto_accept": round(float(acc.mean()) if len(acc) else 0, 4),
        "share_review": round(float((dec == "review").mean()) if len(dec) else 0, 4),
        "share_auto_reject": round(float((dec == "auto_reject").mean()) if len(dec) else 0, 4),
        "candidates": int(len(det)),
        "gt_boxes": int(total_gt),
    }


def pr_grid(cands: dict, total_gt: int, det_thrs=(0.05, 0.1, 0.25, 0.5),
            cls_thrs=(0.0, 0.3, 0.5, 0.7, 0.9, 0.95)) -> list[dict]:
    det, cls = np.asarray(cands["det"], float), np.asarray(cands["cls"], float)
    tp, gid = np.asarray(cands["tp"], bool), np.asarray(cands["gid"], int)
    rows = []
    for dt in det_thrs:
        for ct in cls_thrs:
            sel = (det >= dt) & (cls >= ct)
            n = int(sel.sum())
            rows.append({"det_thr": dt, "cls_thr": ct, "n": n,
                         "precision": round(float(tp[sel].mean()) if n else 1.0, 4),
                         "recall": round(len(set(gid[sel & tp].tolist())) / total_gt if total_gt else 0, 4)})
    return rows
