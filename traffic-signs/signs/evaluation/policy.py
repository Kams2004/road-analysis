"""Decision policy for one detected box (mirrors what the API should apply with the two cards).

  det_conf < detector.per_class[det_cls].auto_reject                -> auto_reject
  no classifier: det_conf >= detector auto_accept -> auto_accept (code traffic_light | unknown_sign), else review
  top1 == not_a_sign and p >= classifier.reject_class_threshold      -> auto_reject   (person, plate, tree ...)
  top1 == not_a_sign below that threshold                            -> review, code unknown_sign
  p < classifier.auto_reject (unknown fallback threshold)            -> review, code unknown_sign
  top1 == unknown_sign                                               -> review
  detector and classifier disagree on light vs sign                  -> review
  p >= classifier.per_class[code].auto_accept (else global)          -> auto_accept
        (mode "assisted": additionally det_conf >= detector auto_accept of that detector class)
  otherwise                                                          -> review
A threshold of 1.0 means "never" (target precision not reachable on TEST): such classes always go to review.
"""
from __future__ import annotations

ACCEPT, REJECT, REVIEW = "auto_accept", "auto_reject", "review"
MODES = ("automatic", "assisted")
DECISION_RULE = __doc__.split("\n", 2)[2].strip()


def _det_thr(det_thr: dict, det_cls: str, key: str) -> float:
    pc = (det_thr.get("per_class") or {}).get(det_cls) or {}
    return float(pc.get(key, det_thr.get(key, 0.0 if key == "auto_reject" else 1.0)))


def decide(det_cls: str, det_conf: float, code: str | None, p: float | None, det_thr: dict,
           cls_thr: dict | None, mode: str = "automatic", unknown: str = "unknown_sign",
           light: str = "traffic_light") -> dict:
    """Returns {"decision", "code", "reason"}."""
    if mode not in MODES:
        raise ValueError(mode)
    if det_conf < _det_thr(det_thr, det_cls, "auto_reject"):
        return {"decision": REJECT, "code": None, "reason": "detector confidence below auto_reject"}
    det_acc = _det_thr(det_thr, det_cls, "auto_accept")
    det_ok = det_acc < 1.0 and det_conf >= det_acc
    if cls_thr is None or code is None or p is None:
        return {"decision": ACCEPT if det_ok else REVIEW, "code": light if det_cls == light else unknown,
                "reason": "detector only"}
    reject_cls = cls_thr.get("reject_class", "not_a_sign")
    if code == reject_cls:
        rthr = float(cls_thr.get("reject_class_threshold", 1.0))
        if rthr < 1.0 and p >= rthr:
            return {"decision": REJECT, "code": reject_cls, "reason": "classifier: not a sign"}
        return {"decision": REVIEW, "code": unknown, "reason": "classifier unsure (not_a_sign below threshold)"}
    if p < float(cls_thr.get("auto_reject", 0.0)):
        return {"decision": REVIEW, "code": unknown, "reason": "classifier confidence below unknown threshold"}
    if code == unknown:
        return {"decision": REVIEW, "code": unknown, "reason": "classifier: unknown sign"}
    if (det_cls == light) != (code == light):
        return {"decision": REVIEW, "code": code, "reason": "detector / classifier disagree (light vs sign)"}
    acc = float(((cls_thr.get("per_class") or {}).get(code) or {}).get("auto_accept", cls_thr.get("auto_accept", 1.0)))
    if acc < 1.0 and p >= acc and (mode == "automatic" or det_ok):
        return {"decision": ACCEPT, "code": code, "reason": "classifier confident"}
    return {"decision": REVIEW, "code": code, "reason": "below auto_accept"}
