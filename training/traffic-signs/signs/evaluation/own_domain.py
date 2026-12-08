"""Figures on OUR videos only (the own test split: whole videos kept out of training) - the ones that tell
whether the models got better where they are used. The public test data (Open Images, GTSRB) says how well the
models learned; these say how they do on a VIASafe dashcam.

    classifier_on_own(...)   validated signs named right, signs of an unlisted type, what the validators
                             rejected (billboards, motorbikes, trees ...) still called a sign
    detector_on_own(...)     signs found and false boxes per 100 frames, at a confidence and after the two-stage
                             decision (what is left for a validator to see)
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def own_test_kinds(crops_dir: Path) -> dict[str, str]:
    """{file name: kind} of the test crops (crops.csv)."""
    out = {}
    meta = crops_dir / "crops.csv"
    if meta.exists():
        with open(meta, newline="") as f:
            for r in csv.DictReader(f):
                if r["split"] == "test":
                    out[r["file"]] = r.get("kind") or ""
    return out


def classifier_on_own(files: list[str], y: np.ndarray, cats: list[str], P: np.ndarray, names: list[str],
                      kinds: dict[str, str], reject: str, unknown: str, model_names: list[str] | None = None) -> dict:
    """`P` over `model_names` (default `names`): another model (the one in service) may know fewer classes -
    a sign whose class it does not have counts as not named."""
    model_names = model_names or names
    sel = [i for i, f in enumerate(files) if kinds.get(Path(f).name) == "own"]
    if not sel or not len(P):
        return {"n": 0}
    top = [model_names[int(P[i].argmax())] for i in sel]
    true = [names[int(y[i])] for i in sel]
    signs = [(t, p) for t, p in zip(true, top) if t not in (reject, unknown)]
    other = [(t, p) for t, p in zip(true, top) if t == unknown]
    neg = [(c, p) for t, p, c in zip(true, top, [cats[i] for i in sel]) if t == reject]
    per: dict = defaultdict(lambda: [0, 0])
    for t, p in signs:
        per[t][0] += int(t == p)
        per[t][1] += 1
    by_cat: dict = defaultdict(lambda: [0, 0])
    for c, p in neg:
        by_cat[c or "rejected"][0] += int(p != reject)
        by_cat[c or "rejected"][1] += 1
    rate = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    return {"n": len(sel),
            "signs": len(signs), "signs_named_right": sum(t == p for t, p in signs),
            "signs_named_right_rate": rate(sum(t == p for t, p in signs), len(signs)),
            "signs_called_not_a_sign": sum(p == reject for _, p in signs),
            "signs_left_unknown": sum(p == unknown for _, p in signs),
            "per_class": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per.items())},
            "wrong": dict(Counter(f"{t} -> {p}" for t, p in signs if t != p).most_common(15)),
            "unlisted_signs": len(other), "unlisted_called_not_a_sign": sum(p == reject for _, p in other),
            "rejected_by_validators": len(neg), "rejected_still_called_a_sign": sum(p != reject for _, p in neg),
            "rejected_still_called_a_sign_rate": rate(sum(p != reject for _, p in neg), len(neg)),
            "rejected_by_reason": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_cat.items())}}


def detector_on_own(cands: dict, own_images: dict[str, int], decisions: np.ndarray | None,
                    confs: tuple[float, ...] = (0.25, 0.5)) -> dict:
    """own_images: {uid: number of true boxes}. Signs found = distinct true boxes matched; false boxes = boxes on
    nothing (a second box on a found sign is not counted as false)."""
    n_img, n_gt = len(own_images), sum(own_images.values())
    if not n_img:
        return {"images": 0}
    idx = [i for i, u in enumerate(cands["image"]) if u in own_images]
    det = np.array([cands["det"][i] for i in idx], float)
    tp = np.array([cands["tp"][i] for i in idx], bool)
    key = [f"{cands['det_cls'][i]}:{cands['gid'][i]}" for i in idx]
    dup = np.array([cands["fp_cat"][i] == "class_confusion_or_duplicate" for i in idx], bool)
    out: dict = {"images": n_img, "true_boxes": n_gt}

    def summary(keep: np.ndarray) -> dict:
        found = len({k for k, t, m in zip(key, tp, keep) if t and m})
        false = int((~tp & ~dup & keep).sum())
        return {"signs_found": found, "found_rate": round(found / n_gt, 4) if n_gt else None,
                "false_boxes": false, "false_per_100_frames": round(100.0 * false / n_img, 1)}
    for c in confs:
        out[f"conf>={c}"] = summary(det >= c)
    if decisions is not None and len(decisions):
        dec = np.array([decisions[i] for i in idx], dtype=object)
        out["left_after_auto_reject"] = summary(dec != "auto_reject")
        out["auto_accepted"] = summary(dec == "auto_accept")
    return out
