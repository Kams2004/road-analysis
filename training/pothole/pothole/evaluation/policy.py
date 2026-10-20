"""Decision policy - mirrors the backend (backend/app/services/ai_validation._propose), location assumed confirmed.

automatic: det_conf <  det.auto_reject -> auto_reject
           cls_p    <= cls.auto_reject -> auto_reject
           cls_p    >= cls.auto_accept -> auto_accept
           else review
assisted (backend default, require_classifier_agreement=true):
           det_conf <  det.auto_reject -> auto_reject
           cls_p    <= cls.auto_reject -> review if det_conf >= det.auto_accept (disagreement) else auto_reject
           det_conf >= det.auto_accept and cls_p >= cls.auto_accept -> auto_accept
           else review
"""
from __future__ import annotations

import numpy as np

ACCEPT, REJECT, REVIEW = "auto_accept", "auto_reject", "review"
MODES = ("automatic", "assisted")


def decide(det_conf: float, cls_p: float | None, det_thr: dict, cls_thr: dict, mode: str = "automatic") -> str:
    return str(decide_many(np.array([det_conf]), None if cls_p is None else np.array([cls_p]),
                           det_thr, cls_thr, mode)[0])


def decide_many(det, cls, det_thr: dict, cls_thr: dict, mode: str = "automatic") -> np.ndarray:
    det = np.asarray(det, float)
    out = np.full(det.shape, REVIEW, dtype=object)
    d_rej = det < float(det_thr["auto_reject"])
    d_high = det >= float(det_thr["auto_accept"])
    if cls is None:  # single stage: detector thresholds only
        out[d_high] = ACCEPT
        out[d_rej] = REJECT
        return out
    cls = np.asarray(cls, float)
    v_rej = cls <= float(cls_thr["auto_reject"])
    v_acc = cls >= float(cls_thr["auto_accept"])
    if mode == "automatic":
        out[v_acc] = ACCEPT
        out[v_rej] = REJECT
    elif mode == "assisted":
        out[d_high & v_acc] = ACCEPT
        out[v_rej & ~d_high] = REJECT
    else:
        raise ValueError(mode)
    out[d_rej] = REJECT
    return out
