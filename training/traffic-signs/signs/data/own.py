"""VIASafe's own data: what the validators decided on the platform, exported read-only from the `datasets` bucket
(one folder per instance):

    <own_dir>/<instance>/frames.jsonl + frames/   box-reviewed frames (Label Studio): boxes traffic_sign / traffic_light,
                                                  no box = the detector's false alarms on our cameras (background)
    <own_dir>/<instance>/crops.jsonl  + crops/    one crop per reviewed detection, cut by the API (padded):
                                                  accepted / corrected -> a sign, rejected by a person -> not a sign
    <own_dir>/labels.json                         {crop id: sign code} - the class of every DISTINCT validated sign,
                                                  checked by eye (the stored class was the old classifier's guess,
                                                  often wrong); only the crops listed here are used as signs.
                                                  "not_a_sign" = validated by mistake (a cloth, a bird) -> a
                                                  counter-example; "drop" = nothing recognisable -> not used

Split by VIDEO (never by frame): the same recording reviewed on two instances is one video, and every frame / crop
of a video goes to the same split, so the test figures are those of roads the models have not seen.
"""
from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path

LOG = logging.getLogger("signs.own")
SPLIT_RATIOS = {"train": 0.70, "val": 0.12, "test": 0.18}
HUMAN_NEGATIVE = "false_positive"


def video_slug(group: str | None) -> str:
    """'TEMCM162_ch2_20261102094-f59d5890__z037' -> 'TEMCM162_ch2_20261102094' (video, whatever the job / minute)."""
    return re.split(r"-[0-9a-f]{8}__z\d+", group or "")[0] or "unknown"


PINNED = "splits.json"


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []


def load(own_dir: Path) -> dict:
    """{'frames': [...], 'crops': [...], 'labels': {...}} with absolute `src` paths; missing files are dropped."""
    frames, crops = [], []
    for inst in sorted(p for p in own_dir.iterdir() if p.is_dir()) if own_dir.is_dir() else []:
        for r in _jsonl(inst / "frames.jsonl"):
            src = inst / "frames" / r["file"]
            if src.exists():
                frames.append({**r, "labels": r.get("labels") or [], "src": str(src), "video": video_slug(r.get("group"))})
        for r in _jsonl(inst / "crops.jsonl"):
            src = inst / "crops" / r["file"]
            if src.exists():
                crops.append({**r, "src": str(src), "video": video_slug(r.get("group"))})
    lab, pin = own_dir / "labels.json", own_dir / PINNED
    return {"frames": frames, "crops": crops, "labels": json.loads(lab.read_text()) if lab.exists() else {},
            "pinned": json.loads(pin.read_text()) if pin.exists() else {}}


def _deal(weights: dict[str, float], ratios: dict[str, float], out: dict[str, str]) -> None:
    """Heaviest first, each to the split furthest below its share. Deterministic. Videos already in `out`
    (pinned) keep their split and count in its share."""
    total = sum(weights.values()) or 1.0
    fill = {s: 0.0 for s in ratios}
    for v, w in weights.items():
        if v in out:
            fill[out[v]] = fill.get(out[v], 0.0) + w
    for v, w in sorted(weights.items(), key=lambda kv: (-kv[1], kv[0])):
        if v in out:
            continue
        s = min(fill, key=lambda x: (fill[x] / total - ratios[x], list(ratios).index(x)))
        fill[s] += w
        out[v] = s


def assign_splits(weights: dict[str, float], ratios: dict[str, float] | None = None,
                  secondary: dict[str, float] | None = None, pinned: dict[str, str] | None = None) -> dict[str, str]:
    """video -> split. Videos with labelled signs (weight > 0) are dealt out by their number of signs, the others
    by `secondary` (their number of frames / crops), so each split gets its share of both. `pinned` videos keep
    the split they had (splits.json): a video a model was tested on must never slide into a later training."""
    ratios = ratios or SPLIT_RATIOS
    out: dict[str, str] = {v: s for v, s in (pinned or {}).items() if v in weights and s in ratios}
    _deal({v: w for v, w in weights.items() if w > 0}, ratios, out)
    _deal({v: float((secondary or {}).get(v, 1.0)) or 1.0 for v, w in weights.items() if w <= 0}, ratios, out)
    return out


def splits(data: dict, ratios: dict[str, float] | None = None) -> dict[str, str]:
    """Weight of a video = its reviewed sign boxes + its validated signs with a known class."""
    w: dict[str, float] = defaultdict(float)
    n: dict[str, float] = defaultdict(float)
    for f in data["frames"]:
        w[f["video"]] += len(f["labels"])
        n[f["video"]] += 1
    for c in data["crops"]:
        w[c["video"]] += 1.0 if data["labels"].get(c["id"]) not in (None, "unknown_sign", "not_a_sign") else 0.0
        n[c["video"]] += 1
    return assign_splits(dict(w), ratios, dict(n), data.get("pinned"))


def pin_splits(own_dir: Path, ratios: dict[str, float] | None = None) -> dict[str, str]:
    """Write the current split of every video to <own_dir>/splits.json (kept ones included). Run it BEFORE new
    data is exported into own_dir, so the videos already used keep their split."""
    split_of = splits(load(own_dir), ratios)
    (own_dir / PINNED).write_text(json.dumps(dict(sorted(split_of.items())), indent=1))
    return split_of


def frame_items(data: dict, split_of: dict[str, str]) -> list[dict]:
    """Detector items in the Open Images selection format (verify_convert): boxes normalised xyxy."""
    items = []
    for f in data["frames"]:
        boxes = []
        for b in f["labels"]:
            cx, cy, w, h = (float(b[k]) for k in ("cx", "cy", "w", "h"))
            boxes.append({"label": b.get("class_name", "traffic_sign"), "xyxy": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]})
        items.append({"id": f["id"], "uid": f"own_{f['id']}", "subset": split_of.get(f["video"], "train"),
                      "role": "pos" if boxes else "neg", "boxes": boxes, "objects": [], "src": f["src"],
                      "video": f["video"]})
    return items


def _key(c: dict) -> tuple:
    return (c["video"], c.get("frame_number"), tuple(round(float(v)) for v in (c.get("box") or [])))


def crop_records(data: dict, split_of: dict[str, str], codes: set[str], unknown: str, reject: str,
                 source: str = "own") -> tuple[list[dict], dict]:
    """Classifier records. Signs: the crops of labels.json (one per distinct sign). Not a sign: what a PERSON
    rejected as an AI mistake, once per object (the same detection reviewed on two instances counts once);
    automatic rejections are not used - nobody checked them."""
    recs, rep = [], {"signs": defaultdict(int), "not_a_sign": defaultdict(int), "unknown_codes": defaultdict(int),
                     "skipped_automatic_rejections": 0}
    labels = data["labels"]
    used = set()
    for c in data["crops"]:
        code = labels.get(c["id"])
        if code is None:
            continue
        if code == "drop":                      # nothing recognisable: neither a sign nor a counter-example
            rep["left_out"] = rep.get("left_out", 0) + 1
            continue
        if code == "not_a_sign":
            code = reject
        elif code == "unknown_sign":
            code = unknown
        elif code not in codes:
            rep["unknown_codes"][code] += 1
            continue
        used.add(_key(c))
        recs.append({"split": split_of.get(c["video"], "train"), "code": code, "kind": "own",
                     "category": "validated", "src": c["src"], "box": None, "uid": f"own_{c['id']}", "source": source})
        rep["signs" if code != reject else "not_a_sign"][code if code != reject else "validated_by_mistake"] += 1
    for c in data["crops"]:
        if c.get("decision") != "rejected" or c["id"] in labels:
            continue
        if c.get("decided_by") != "human" or (c.get("kind") or HUMAN_NEGATIVE) != HUMAN_NEGATIVE:
            rep["skipped_automatic_rejections"] += 1
            continue
        k = _key(c)
        if k in used:
            continue
        used.add(k)
        recs.append({"split": split_of.get(c["video"], "train"), "code": reject, "kind": "own",
                     "category": c.get("reason") or "rejected", "src": c["src"], "box": None,
                     "uid": f"own_{c['id']}", "source": source})
        rep["not_a_sign"][c.get("reason") or "rejected"] += 1
    return recs, {k: (dict(v) if isinstance(v, defaultdict) else v) for k, v in rep.items()}


def background_frames(data: dict, split_of: dict[str, str]) -> dict[str, list[str]]:
    """Reviewed frames without any sign, per split: the backgrounds of the synthetic crops."""
    out: dict[str, list[str]] = defaultdict(list)
    for f in data["frames"]:
        if not f["labels"]:
            out[split_of.get(f["video"], "train")].append(f["src"])
    return dict(out)
