"""Stage 6 - evaluate both models on TEST and calibrate the decision thresholds (see evaluation/policy.py).

Classifier (TEST crops, cut like the API):
  per_class[code].auto_accept = smallest P(code) such that every stricter threshold keeps precision >= target among
      crops predicted as `code` (needs min_accept_support_class crops, else 1.0 = always review);
  auto_accept (global)        = same rule pooled over all sign codes (fallback for classes without a value);
  auto_reject (unknown rule)  = largest top-1 probability below which predictions become `unknown_sign` while
      losing <= max_recall_loss of the correct predictions;
  reject_class_threshold      = smallest P(not_a_sign) whose auto-rejections reach the target precision.
Detector (TEST images, matching per class at IoU iou_match): per detector class auto_accept (precision target) and
  auto_reject (<= max_recall_loss of the reachable recall); global values pooled over both classes.
Two-stage (TEST images): detector -> API-identical crop -> classifier -> policy, in modes automatic / assisted;
  false positives attributed to person / motorcycle / plate / billboard / tree / street light / ... boxes.
"""
from __future__ import annotations

import csv
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from ..classification.cropping import attribute_category, iou_matrix, padded_crop, read_yolo_labels_cls
from ..classification.evaluate import (class_names, classification_metrics, list_test_crops,
                                       not_a_sign_confusions, predict_probs, save_confusion)
from ..common import cap_threads, fmt_dur, path, write_json_atomic
from ..common.notify import Notifier, kv_table
from ..data.taxonomy import load_taxonomy
from ..detection.evaluate import fp_by_category, validate_test
from .own_domain import classifier_on_own, detector_on_own, own_test_kinds
from .policy import DECISION_RULE, MODES, decide

LOG = logging.getLogger("signs.eval")
UNREACHABLE = 1.0


# ============================================================================ generic helpers (pure, tested)
def match_predictions(pred_xyxy: np.ndarray, pred_conf: np.ndarray, gt_xyxy: np.ndarray, iou_thr: float):
    """Greedy (by confidence) one-to-one matching. Returns (tp bool array, gt index or -1)."""
    n = len(pred_conf)
    tp = np.zeros(n, bool)
    gid = -np.ones(n, int)
    if not n or not len(gt_xyxy):
        return tp, gid
    ious = iou_matrix(pred_xyxy, gt_xyxy)
    used = set()
    for i in np.argsort(-pred_conf):
        for j in np.argsort(-ious[i]):
            if ious[i, j] < iou_thr:
                break
            if j not in used:
                used.add(int(j))
                tp[i], gid[i] = True, int(j)
                break
    return tp, gid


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
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    best_k = -1
    for i in range(len(s)):
        if not last_of_tie[i]:
            continue
        if k[i] >= min_support and prec[i] < target:
            break
        if k[i] >= min_support:
            best_k = i
    if best_k < 0:
        return UNREACHABLE, {"reachable": False, "support": 0}
    return float(s[best_k]), {"reachable": True, "support": int(k[best_k]), "precision": round(float(prec[best_k]), 4)}


def choose_reject_threshold(scores, tp, gt_ids, total_gt: int, max_loss: float,
                            baseline_recall: float | None = None) -> tuple[float, dict]:
    """Largest threshold r such that recall(score >= r) >= baseline - max_loss."""
    scores, tp, gt_ids = np.asarray(scores, float), np.asarray(tp, bool), np.asarray(gt_ids)
    if not len(scores) or not total_gt:
        return 0.0, {"recall_loss": 0.0}
    base = baseline_recall if baseline_recall is not None else precision_recall(scores, tp, gt_ids, total_gt, -1)[1]
    best: dict = {}
    for sc, ok, g in zip(scores, tp, gt_ids):
        if ok:
            k = g.item() if hasattr(g, "item") else g
            best[k] = max(best.get(k, -1.0), float(sc))
    gt_scores = np.sort(np.array(list(best.values())))
    allowed = int(np.floor((max_loss + 1e-12) * total_gt - (base * total_gt - len(gt_scores)) + 1e-9))
    allowed = max(0, min(allowed, len(gt_scores)))
    if allowed == 0:
        thr = float(gt_scores[0]) if len(gt_scores) else 0.0
    elif allowed >= len(gt_scores):
        thr = float(gt_scores[-1]) + 1e-6
    else:
        thr = float(gt_scores[allowed])
    rec = precision_recall(scores, tp, gt_ids, total_gt, thr)[1]
    return thr, {"baseline_recall": round(base, 4), "recall": round(rec, 4), "recall_loss": round(base - rec, 4)}


def _floor4(x: float) -> float:
    return float(np.floor(x * 1e4) / 1e4)


def _ceil4(x: float) -> float:
    return float(min(UNREACHABLE, np.ceil(x * 1e4 - 1e-9) / 1e4))


# ============================================================================ classifier calibration (pure)
def calibrate_classifier(P: np.ndarray, y: np.ndarray, names: list[str], target: float, max_loss: float,
                         min_support: int, min_support_class: int, reject: str = "not_a_sign",
                         unknown: str = "unknown_sign") -> dict:
    P, y = np.asarray(P, float).reshape(len(y), len(names)), np.asarray(y, int)
    top1 = P.argmax(1) if len(y) else np.zeros(0, int)
    p = P.max(1) if len(y) else np.zeros(0)
    correct = top1 == y
    ri = names.index(reject) if reject in names else -1
    ui = names.index(unknown) if unknown in names else -1
    per_class = {}
    for ci, c in enumerate(names):
        if ci == ri:
            continue
        sel = top1 == ci
        thr, info = choose_accept_threshold(P[sel, ci], y[sel] == ci, target, min_support_class)
        per_class[c] = {"auto_accept": _ceil4(thr), "support": info.get("support", 0),
                        "precision": info.get("precision"), "test_predictions": int(sel.sum())}
    sign = (top1 != ri) & (top1 != ui)
    g_thr, g_info = choose_accept_threshold(p[sign], correct[sign], target, min_support)
    not_rej = top1 != ri
    rej_thr, rej_info = choose_reject_threshold(p[not_rej], correct[not_rej], np.arange(int(not_rej.sum())),
                                                int(not_rej.sum()), max_loss)
    auto_reject = max(0.0, min(_floor4(rej_thr), _ceil4(g_thr)))
    if ri >= 0:
        sel = top1 == ri
        r_thr, r_info = choose_accept_threshold(p[sel], y[sel] == ri, target, min_support_class)
        r_thr = _ceil4(r_thr)
        real_sign = y != ri
        wrongly = real_sign & (top1 == ri) & (p >= r_thr) & (r_thr < 1.0)
        r_info["signs_auto_rejected"] = int(wrongly.sum())
        r_info["signs_auto_rejected_rate"] = round(float(wrongly.sum() / max(1, real_sign.sum())), 4)
    else:
        r_thr, r_info = UNREACHABLE, {"reachable": False}
    return {"auto_accept": _ceil4(g_thr), "auto_reject": auto_reject, "target_precision": target,
            "per_class": per_class, "reject_class": reject, "reject_class_threshold": r_thr,
            "unknown_class": unknown, "accept_info": g_info, "reject_info": rej_info, "reject_class_info": r_info,
            "fallback_rule": f"top-1 probability < auto_reject ({auto_reject}) -> code '{unknown}' (review); "
                             f"top-1 '{reject}' with p >= {r_thr} -> auto_reject"}


# ============================================================================ detector calibration (pure)
def calibrate_detector(cands: dict, total_gt: dict[str, int], names: list[str], target: float, max_loss: float,
                       min_support: int) -> dict:
    cls = np.asarray(cands["det_cls"], dtype=object)
    det = np.asarray(cands["det"], float)
    tp = np.asarray(cands["tp"], bool)
    gid = np.asarray(cands["gid"], int)
    per = {}
    for n in names:
        sel = cls == n
        if not total_gt.get(n) and not sel.any():
            per[n] = {"auto_accept": UNREACHABLE, "auto_reject": 0.0, "note": "no test data"}
            continue
        base = precision_recall(det[sel], tp[sel], gid[sel], total_gt.get(n, 0), -1)[1]
        r, rinfo = choose_reject_threshold(det[sel], tp[sel], gid[sel], total_gt.get(n, 0), max_loss, base)
        a, ainfo = choose_accept_threshold(det[sel], tp[sel], target, min_support)
        per[n] = {"auto_accept": _ceil4(a), "auto_reject": _floor4(min(r, float(det[sel].max()) if sel.any() else 0)),
                  "support": ainfo.get("support", 0), "precision": ainfo.get("precision"),
                  "accept_info": ainfo, "reject_info": rinfo}
    # global (pooled) values: gid made unique per class
    ugid = np.array([f"{c}:{g}" for c, g in zip(cls, gid)], dtype=object)
    tot = sum(total_gt.values())
    r, rinfo = choose_reject_threshold(det, tp, ugid, tot, max_loss)
    a, ainfo = choose_accept_threshold(det, tp, target, min_support)
    return {"auto_accept": _ceil4(a), "auto_reject": _floor4(min(r, float(det.max()) if len(det) else 0.0)),
            "target_precision": target, "per_class": per, "accept_info": ainfo, "reject_info": rinfo}


def two_stage_metrics(cands: dict, total_gt: int, det_thr: dict, cls_thr: dict | None, mode: str,
                      unknown: str, light: str) -> tuple[dict, np.ndarray]:
    """Decisions for every candidate box + summary (box-level precision of auto-accepts, recall kept)."""
    n = len(cands["det"])
    dec = np.empty(n, dtype=object)
    codes = np.empty(n, dtype=object)
    for i in range(n):
        d = decide(cands["det_cls"][i], float(cands["det"][i]), cands["code"][i] if cls_thr else None,
                   float(cands["p"][i]) if cls_thr else None, det_thr, cls_thr, mode, unknown, light)
        dec[i], codes[i] = d["decision"], d["code"]
    tp = np.asarray(cands["tp"], bool)
    ugid = np.array([f"{c}:{g}" for c, g in zip(cands["det_cls"], cands["gid"])], dtype=object)
    acc, not_rej = dec == "auto_accept", dec != "auto_reject"
    base = len(set(ugid[tp].tolist())) / total_gt if total_gt else 0.0
    kept = len(set(ugid[tp & not_rej].tolist())) / total_gt if total_gt else 0.0
    return {"mode": mode, "candidates": n, "gt_boxes": total_gt,
            "auto_accept_precision": round(float(tp[acc].mean()) if acc.any() else 1.0, 4),
            "auto_accept_recall": round(len(set(ugid[tp & acc].tolist())) / total_gt if total_gt else 0.0, 4),
            "baseline_recall": round(base, 4), "recall_after_rejects": round(kept, 4),
            "recall_loss": round(base - kept, 4),
            "share_auto_accept": round(float(acc.mean()) if n else 0.0, 4),
            "share_review": round(float((dec == "review").mean()) if n else 0.0, 4),
            "share_auto_reject": round(float((dec == "auto_reject").mean()) if n else 0.0, 4)}, dec


# ============================================================================ model passes
def collect_candidates(det_model, cls_model, ds: Path, items: list[dict], objects: dict, cfg: dict,
                       det_names: list[str], cls_names_: list[str]) -> tuple[dict, dict]:
    cal = cfg["calibrate"]
    imgsz, pad = int(cfg["detector"]["imgsz"]), float(cfg["crops"]["pad_ratio"])
    cls_imgsz = int(cfg["classifier"]["imgsz"])
    out = {k: [] for k in ("det_cls", "det", "tp", "gid", "fp_cat", "code", "p", "image")}
    total_gt: dict[str, int] = defaultdict(int)
    offset: dict[str, int] = defaultdict(int)
    for n, m in enumerate(items, 1):
        W, H = int(m["w"]), int(m["h"])
        gt, gcls = read_yolo_labels_cls(ds / "labels" / m["split"] / (m["uid"] + ".txt"), W, H)
        for ci, cname in enumerate(det_names):
            total_gt[cname] += int((gcls == ci).sum())
        r = det_model.predict(str(ds / m["image"]), conf=float(cal["det_conf_min"]), imgsz=imgsz, device="cpu",
                              verbose=False)[0]
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            pcls = r.boxes.cls.cpu().numpy().astype(int)
            tp = np.zeros(len(conf), bool)
            gid = -np.ones(len(conf), int)
            for ci, cname in enumerate(det_names):
                sel = np.where(pcls == ci)[0]
                t, g = match_predictions(xyxy[sel], conf[sel], gt[gcls == ci], float(cal["iou_match"]))
                tp[sel] = t
                gid[sel] = np.where(g >= 0, g + offset[cname], -1)
            objs = [(o["label"], (o["xyxy"][0] * W, o["xyxy"][1] * H, o["xyxy"][2] * W, o["xyxy"][3] * H))
                    for o in objects.get(m["uid"], {}).get("objects", [])]
            cats = []
            for i in range(len(conf)):
                if tp[i]:
                    cats.append("")
                elif len(gt) and iou_matrix(xyxy[i:i + 1], gt).max() >= float(cal["iou_match"]):
                    cats.append("class_confusion_or_duplicate")
                else:
                    cats.append(attribute_category(xyxy[i], objs, float(cal.get("fp_ioa_min", 0.5))))
            with Image.open(ds / m["image"]) as im:
                im = im.convert("RGB")
                crops = [padded_crop(im, b, pad) for b in xyxy]
            P = predict_probs(cls_model, crops, cls_imgsz) if cls_model is not None else np.zeros((len(conf), 1))
            out["det_cls"] += [det_names[c] for c in pcls]
            out["det"] += conf.astype(float).tolist()
            out["tp"] += tp.tolist()
            out["gid"] += gid.tolist()
            out["fp_cat"] += cats
            out["code"] += [cls_names_[k] for k in P.argmax(1)] if cls_model is not None else [None] * len(conf)
            out["p"] += P.max(1).astype(float).tolist()
            out["image"] += [m["uid"]] * len(conf)
        for ci, cname in enumerate(det_names):
            offset[cname] += int((gcls == ci).sum())
        if n % 200 == 0:
            LOG.info("two-stage eval %d/%d", n, len(items))
    return out, dict(total_gt)


def own_rows(own_dom: dict) -> dict:
    """E-mail lines of the own-video figures: the new models, then the ones in service on the same data."""
    rows = {}
    for title, ck, dk in (("new", "classifier", "detector"), ("in service", "classifier_in_service", "detector_in_service")):
        c, d = own_dom.get(ck) or {}, own_dom.get(dk) or {}
        if c.get("n"):
            rows[f"  {title}: signs named right"] = f"{c['signs_named_right']}/{c['signs']}"
            rows[f"  {title}: rejected objects still called a sign"] = \
                f"{c['rejected_still_called_a_sign']}/{c['rejected_by_validators']}"
        for k in ("conf>=0.25", "left_after_auto_reject"):
            if d.get(k):
                rows[f"  {title}: detector {k}"] = (f"signs found {d[k]['signs_found']}/{d['true_boxes']}, "
                                                   f"false boxes {d[k]['false_boxes']} on {d['images']} frames")
    return rows


def run(cfg: dict, notifier: Notifier | None) -> dict:
    from ultralytics import YOLO

    t0 = time.time()
    cap_threads(cfg)
    tax = load_taxonomy(cfg)
    ds, runs = path(cfg, "dataset_dir"), path(cfg, "runs_dir")
    out = runs / "eval"
    out.mkdir(parents=True, exist_ok=True)
    cal = cfg["calibrate"]
    target, max_loss = float(cal["target_precision"]), float(cal["max_recall_loss"])
    det_model = YOLO(str(runs / "detector" / "train" / "weights" / "best.pt"))
    cls_model = YOLO(str(runs / "classifier" / "train" / "weights" / "best.pt"))
    det_names = tax.detector_classes
    names = class_names(cls_model)

    # ---- detector, ultralytics val on TEST
    LOG.info("detector validation on test split")
    det_metrics = validate_test(det_model, ds, cfg, out, det_names)
    LOG.info("detector test: %s", {k: v for k, v in det_metrics.items() if k != "per_class"})

    # ---- classifier on TEST crops
    files, y, cats = list_test_crops(path(cfg, "crops_dir"), names)
    P = predict_probs(cls_model, files, int(cfg["classifier"]["imgsz"])) if files else np.zeros((0, len(names)))
    cls_metrics = classification_metrics(P, y, names)
    if cls_metrics.get("n"):
        save_confusion(cls_metrics["confusion_matrix"], names, out / "classifier_confusion_matrix.png",
                       out / "classifier_confusion_matrix.csv")
    nas_conf = not_a_sign_confusions(P, y, cats, names, tax.reject)
    cls_thr = calibrate_classifier(P, y, names, target, max_loss, int(cal.get("min_accept_support", 20)),
                                   int(cal.get("min_accept_support_class", 10)), tax.reject, tax.unknown)
    LOG.info("classifier test: top1 %s top5 %s", cls_metrics.get("top1_acc"), cls_metrics.get("top5_acc"))

    # ---- two-stage on TEST images
    with open(ds / "manifest.csv", newline="") as f:
        man = [m for m in csv.DictReader(f) if m["split"] == "test"]
    objects = {}
    if (ds / "objects.jsonl").exists():
        for ln in (ds / "objects.jsonl").read_text().splitlines():
            if ln.strip():
                d = json.loads(ln)
                if d["split"] == "test":
                    objects[d["uid"]] = d
    cands, total_gt = collect_candidates(det_model, cls_model, ds, man, objects, cfg, det_names, names)
    det_thr = calibrate_detector(cands, total_gt, det_names, target, max_loss, int(cal.get("min_accept_support", 20)))
    tot = sum(total_gt.values())
    two_stage, decisions = {}, {}
    for mode in MODES:
        two_stage[mode], decisions[mode] = two_stage_metrics(cands, tot, det_thr, cls_thr, mode, tax.unknown, tax.light)
    det_only, _ = two_stage_metrics(cands, tot, det_thr, None, "automatic", tax.unknown, tax.light)
    det_rej = {n: det_thr["per_class"][n]["auto_reject"] for n in det_names}
    fps = fp_by_category(cands, decisions, det_rej)

    # ---- our own videos only (whole videos kept out of training) + the models in service on the same data
    kinds = own_test_kinds(path(cfg, "crops_dir"))
    own_gt = {}
    for m in man:
        if m["uid"].startswith("own_"):
            _, gcls = read_yolo_labels_cls(ds / "labels" / m["split"] / (m["uid"] + ".txt"), int(m["w"]), int(m["h"]))
            own_gt[m["uid"]] = int(len(gcls))
    own_dom = {"classifier": classifier_on_own(files, y, cats, P, names, kinds, tax.reject, tax.unknown),
               "detector": detector_on_own(cands, own_gt, decisions.get("automatic"))}
    base = cal.get("baseline") or {}
    try:
        if own_gt and base.get("detector") and Path(base["detector"]).exists():
            b_det = YOLO(str(base["detector"]))
            b_cands, _ = collect_candidates(b_det, None, ds, [m for m in man if m["uid"] in own_gt], objects, cfg,
                                            det_names, names)
            own_dom["detector_in_service"] = detector_on_own(b_cands, own_gt, None)
        if kinds and base.get("classifier") and Path(base["classifier"]).exists():
            b_cls = YOLO(str(base["classifier"]))
            b_names = class_names(b_cls)
            own_files = [f for f in files if kinds.get(Path(f).name) == "own"]
            own_y = np.array([yy for f, yy in zip(files, y) if kinds.get(Path(f).name) == "own"], int)
            own_cats = [c for f, c in zip(files, cats) if kinds.get(Path(f).name) == "own"]
            b_P = predict_probs(b_cls, own_files, int(base.get("classifier_imgsz", cfg["classifier"]["imgsz"])))
            own_dom["classifier_in_service"] = classifier_on_own(own_files, own_y, own_cats, b_P, names, kinds,
                                                                tax.reject, tax.unknown, b_names)
    except Exception as e:  # noqa: BLE001 - the comparison must never lose the evaluation itself
        LOG.warning("comparison with the models in service failed: %s", e)
        own_dom["in_service_error"] = f"{type(e).__name__}: {e}"
    LOG.info("own videos: %s", json.dumps(own_dom)[:1500])

    result = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "test_images": len(man), "own_videos": own_dom,
              "detector": det_metrics, "classifier": {k: v for k, v in cls_metrics.items() if k != "confusion_matrix"},
              "classifier_names": names, "not_a_sign_test_confusions": nas_conf,
              "thresholds": {"detector": det_thr, "classifier": cls_thr},
              "two_stage": two_stage, "detector_only": det_only, "false_positives_by_category": fps,
              "decision_rule": DECISION_RULE, "target_precision": target, "max_recall_loss": max_loss,
              "seconds": round(time.time() - t0)}
    write_json_atomic(out / "evaluation.json", result)
    write_json_atomic(out / "candidates.json", {"total_gt": total_gt, **cands})
    if notifier:
        worst = sorted(((c, v["recall"]) for c, v in cls_metrics.get("per_class", {}).items()
                        if v.get("recall") is not None), key=lambda kv: kv[1])[:5]
        never = [c for c, v in cls_thr["per_class"].items() if v["auto_accept"] >= 1.0]
        rows = {"det mAP50 / mAP50-95": f"{det_metrics['mAP50']} / {det_metrics['mAP50_95']}",
                **{f"det {k} mAP50": v.get("mAP50") for k, v in det_metrics["per_class"].items()},
                "cls top1 / top5": f"{cls_metrics.get('top1_acc')} / {cls_metrics.get('top5_acc')}",
                "cls lowest recall": ", ".join(f"{c}={r}" for c, r in worst),
                "det thresholds": ", ".join(f"{n}: accept {v['auto_accept']} reject {v['auto_reject']}"
                                            for n, v in det_thr["per_class"].items()),
                "cls global accept / unknown threshold": f"{cls_thr['auto_accept']} / {cls_thr['auto_reject']}",
                "not_a_sign reject threshold": cls_thr["reject_class_threshold"],
                "classes never auto-accepted": f"{len(never)} ({', '.join(never[:10])})",
                **{f"automatic {k}": v for k, v in two_stage["automatic"].items() if k not in ("mode",)},
                "assisted auto-accept precision": two_stage["assisted"]["auto_accept_precision"],
                "FALSE POSITIVES (detector -> after classifier -> auto-accepted)": "",
                **{f"  {c}": f"{v['detector_fp']} -> {v['after_classifier']} -> {v['auto_accepted']}"
                   for c, v in fps.items()},
                "not_a_sign test crops called a sign": ", ".join(f"{c}={v['predicted_as_sign']}/{v['n']}"
                                                                 for c, v in nas_conf.items()),
                "OUR VIDEOS (test videos kept out of training)": "",
                **own_rows(own_dom),
                "time": fmt_dur(time.time() - t0)}
        t, h = kv_table(rows, "Evaluation + calibration (TEST split)")
        notifier.send("evaluation + calibration done", t, h)
    return {"evaluation": str(out / "evaluation.json"), "detector_mAP50": det_metrics["mAP50"],
            "classifier_top1": cls_metrics.get("top1_acc"), "two_stage": two_stage["automatic"]}
