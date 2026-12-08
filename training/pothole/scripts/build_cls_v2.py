"""
Crop dataset of the pothole crop classifier v2 (pothole / degraded_road / not_pothole), Cameroon dashcam frames.

Sources (all cut from the clean frames with the SAME square crop as the backend, model_registry.square_crop_box):
  gt             boxes drawn / checked in Label Studio (dataset v3 labels)                        -> pothole | degraded_road
  v3_match       boxes of detector v3 that lie on an annotated box (IoU >= 0.30): the detector's own framing
  v3_false       boxes of detector v3 on nothing annotated (reviewed frames): its real mistakes   -> not_pothole
  prod_rejected  boxes of the previous detector that a validator rejected as a false positive     -> not_pothole
  review         decisions taken on the TEST instance (detector v3 run again on the videos)        -> the 3 classes

Splits: dataset v3 `test` frames stay TEST (the detector never trained on them); its train + val frames are the
pool, of which --val-share of the groups (video + job + minute) is the classifier's validation. Reviews of the
videos named in --holdout are TEST too, and every other crop of those videos is taken OUT of train / val, so the
classifier has not seen them. Reviews of the videos named in --val-videos are VALIDATION (the model is chosen on
the validators' decisions too, not only on annotated frames). Name a vehicle ("Mint0314") to keep all its videos
together: two hours of the same vehicle are the same road.

Rejections whose reason is in --skip-reasons (default `trop_petit`: a real hole, too small to matter - the width
rule of the pipeline drops those, a crop has lost the scale) are left out of train / val; in TEST they stay, so
the evaluation can show them apart. That does NOT make them new videos: a reviewed video that is also in dataset v3 is
one the DETECTOR trained on (crops.csv `known_video` = 1, report.json `review_videos`). Only reviews of videos
absent from dataset v3 measure "a video no model has seen" - the evaluation keeps the two apart.

Inputs (CSV with a header line, exported read-only with psql's copy ... to stdout):
  --prod     production:    select s.id, s.frame_key, s.decision, s.decided_by, coalesce(s.reason_code,'') reason,
             coalesce(s.rejection_kind,'') kind, coalesce(s.confidence,0) conf, d.bbox_x1 dx1, d.bbox_y1 dy1,
             d.bbox_x2 dx2, d.bbox_y2 dy2 from training_samples s join detections d on d.id=s.id
             where s.detection_type='pothole' and s.state='active'
  --reviews  test instance: select s.id, s.job_id, j.filename, s.frame_key, d.frame_clean_url, s.decision,
             s.decided_by, coalesce(s.reason_code,'') reason, coalesce(s.rejection_kind,'') kind,
             s.classifier_class cls, s.bbox_x1, s.bbox_y1, s.bbox_x2, s.bbox_y2, coalesce(s.confidence,0) conf,
             d.frame_width, d.frame_height from training_samples s join detections d on d.id=s.id
             join jobs j on j.id=s.job_id where s.detection_type='pothole' and s.state='active'
  --review-frames  the clean frames of those reviews, <job id[:8]>/<file name of frame_clean_url>

    python build_cls_v2.py            # paths below; writes <out>/{train,val,test}/<class>/*.jpg, crops.csv, report.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

CLASSES = ("pothole", "degraded_road", "not_pothole")
V3_NAMES = {0: "pothole", 1: "degraded_road"}


def square_crop_box(x1, y1, x2, y2, width, height, pad_ratio, min_side=0):
    """Same arithmetic as backend/app/modules/m05_ai_detection/model_registry.square_crop_box."""
    side = int(round(max(x2 - x1, y2 - y1) * (1.0 + 2.0 * pad_ratio)))
    side = max(1, min(max(side, int(min_side)), width, height))
    sx = int(round((x1 + x2) / 2.0 - side / 2.0))
    sy = int(round((y1 + y2) / 2.0 - side / 2.0))
    sx = min(max(0, sx), width - side)
    sy = min(max(0, sy), height - side)
    return sx, sy, sx + side, sy + side


# the backend's test vectors (tests/test_training_data.py): a drift between the two would train on other crops
assert square_crop_box(300, 400, 342, 420, 704, 576, 0.25, 48) == (290, 378, 353, 441)
assert square_crop_box(100, 100, 110, 106, 704, 576, 0.25, 48) == (81, 79, 129, 127)
assert square_crop_box(2, 500, 60, 574, 704, 576, 0.25, 48) == (0, 465, 111, 576)


def video_slug(name: str, maxlen: int = 24) -> str:
    """Same rule as backend/app/modules/m06_hazards/training_data/layout.slug: the video part of a frame key."""
    s = re.sub(r"[^A-Za-z0-9]+", "_", (name or "").rsplit("/", 1)[-1]).strip("_")
    s = re.sub(r"_+", "_", s)
    if s.lower().endswith(("_mp4", "_avi", "_mov", "_mkv", "_jpg", "_png")):
        s = s[:-4]
    return s[:maxlen].strip("_") or "video"


def video_of(stem: str) -> str:
    """Video slug of a frame key '<video slug>-<job id[:8]>__z<minute>__t<ms>'."""
    return stem.split("__")[0].rsplit("-", 1)[0]


assert video_slug("TEMCM276_ch2_20261102100000_20261102110000__.mp4") == "TEMCM276_ch2_20261102100"
assert video_slug("LTTR 458 AV_24_04 (2).mp4") == "LTTR_458_AV_24_04_2"
assert video_of("LTTR_458_AV_24_04_2-46948356__z000__t00009523") == "LTTR_458_AV_24_04_2"


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def cover(a, b) -> float:
    """Share of the smaller of the two boxes lying inside the other."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


def group_of(stem: str) -> str:
    p = stem.split("__")
    return "__".join(p[:2]) if len(p) >= 3 else stem


def in_val(group: str, share: float) -> bool:
    return int(hashlib.md5(group.encode()).hexdigest()[:8], 16) % 1000 < share * 1000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v3", default="/work/data/v3")
    ap.add_argument("--preds", default="/work/cls_v2/v3_preds.jsonl")
    ap.add_argument("--prod", default="/work/cls_v2/prod_samples.csv")
    ap.add_argument("--reviews", default="/work/cls_v2/test_samples.csv")
    ap.add_argument("--review-frames", default="/work/size_exp/frames")
    ap.add_argument("--out", default="/work/cls_v2/data")
    ap.add_argument("--pad", type=float, default=0.25)
    ap.add_argument("--min-side", type=int, default=48)
    ap.add_argument("--max-side", type=int, default=320, help="larger crops are shrunk for storage (the model reads 224)")
    ap.add_argument("--pred-conf", type=float, default=0.10, help="detector v3 boxes kept from this confidence")
    ap.add_argument("--val-share", type=float, default=0.12)
    ap.add_argument("--holdout", default="TEMCM276_ch2_20261102100000,Mint0641_ch2_20261103173000",
                    help="reviewed videos kept for the final check (parts of the file name)")
    ap.add_argument("--val-videos", default="", help="reviewed videos used as validation (parts of the file name)")
    ap.add_argument("--binary", action="store_true",
                    help="two classes (pothole / not_pothole): degraded road counts as pothole - the detector names "
                         "the subtype, the filter only answers 'road damage or not'")
    ap.add_argument("--skip-videos", default="", help="reviewed videos left out everywhere (parts of the file name), "
                                                      "e.g. a camera mounted upside down")
    ap.add_argument("--skip-reasons", default="trop_petit",
                    help="rejection reasons left out of train / val (kept in test, scored apart)")
    ap.add_argument("--repeat-v3-false", type=int, default=2, help="copies of a detector-v3 mistake in TRAIN")
    ap.add_argument("--repeat-review", type=int, default=3, help="copies of a test-instance review crop in TRAIN")
    a = ap.parse_args()

    v3, out = Path(a.v3), Path(a.out)
    stats: Counter = Counter()
    rows: list[dict] = []
    holdout = [h for h in a.holdout.split(",") if h]
    val_videos = [h for h in a.val_videos.split(",") if h]
    skip_reasons = {r for r in a.skip_reasons.split(",") if r}
    skip_videos = [h for h in a.skip_videos.split(",") if h]
    classes = ("pothole", "not_pothole") if a.binary else CLASSES
    holdout_slugs = {video_slug(h) for h in holdout}
    known_videos: set[str] = set()              # videos of dataset v3 = videos the detector trained on

    # ── annotated frames: Label Studio boxes, detector v3 boxes, rejected boxes of the previous detector ──
    prod = defaultdict(list)
    for r in csv.DictReader(open(a.prod)):
        prod[r["frame_key"]].append(r)
    for line in open(a.preds):
        o = json.loads(line)
        stem, split, W, H = o["stem"], o["split"], o["w"], o["h"]
        lab = v3 / split / "labels" / (stem + ".txt")
        gts = []
        if lab.exists():
            for l in lab.read_text().splitlines():
                t = l.split()
                if len(t) >= 5:
                    c, cx, cy, bw, bh = int(t[0]), *map(float, t[1:5])
                    gts.append((V3_NAMES[c], ((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H)))
        known_videos.add(video_of(stem))
        if split != "test" and video_of(stem) in holdout_slugs:
            stats["annotated frames left out: video kept for the final check"] += 1
            continue
        cs = "test" if split == "test" else ("val" if in_val(group_of(stem), a.val_share) else "train")
        frame = f"{split}/images/{stem}.jpg"
        base = {"split": cs, "frame": frame, "root": "v3", "stem": stem, "w": W, "h": H, "reason": "", "conf": ""}
        for cls, box in gts:
            rows.append({**base, "cls": cls, "source": "gt", "box": box})
        false_boxes = []
        for pcls, conf, x1, y1, x2, y2 in o["boxes"]:
            if conf < a.pred_conf:
                continue
            box = (x1, y1, x2, y2)
            best = max(gts, key=lambda g: iou(box, g[1]), default=None)
            m = iou(box, best[1]) if best else 0.0
            if best and m >= 0.30:
                rows.append({**base, "cls": best[0], "source": "v3_match", "box": box, "conf": conf})
            elif m < 0.05 and all(cover(box, g[1]) < 0.20 for g in gts):
                rows.append({**base, "cls": "not_pothole", "source": "v3_false", "box": box, "conf": conf})
                false_boxes.append(box)
            else:
                stats["v3 boxes left out: partly on an annotated box"] += 1
        for s in prod.get(stem, ()):
            if s["decided_by"] != "human" or s["decision"] != "rejected":
                continue
            if s["kind"] != "false_positive":
                stats[f"rejections left out: kind {s['kind'] or '?'}"] += 1
                continue
            box = tuple(float(s[k]) for k in ("dx1", "dy1", "dx2", "dy2"))
            if any(iou(box, g[1]) >= 0.05 or cover(box, g[1]) >= 0.20 for g in gts):
                stats["rejections left out: an annotated box lies there"] += 1
                continue
            if any(iou(box, f) >= 0.50 for f in false_boxes):
                stats["rejections left out: same place as a detector-v3 box"] += 1
                continue
            rows.append({**base, "cls": "not_pothole", "source": "prod_rejected", "box": box,
                         "reason": s["reason"], "conf": s["conf"]})

    # ── decisions taken on the test instance (detector v3 run again; most videos are also in dataset v3) ──
    for s in csv.DictReader(open(a.reviews)):
        if s["decided_by"] != "human":
            continue
        if any(h in s["filename"] for h in skip_videos):
            stats["reviews left out: video skipped"] += 1
            continue
        if s["decision"] in ("accepted", "corrected") or s["kind"] == "real_redundant":
            cls = s["cls"] if s["cls"] in ("pothole", "degraded_road") else "pothole"
        elif s["decision"] == "rejected" and s["kind"] == "false_positive":
            cls = "not_pothole"
        else:
            stats[f"reviews left out: {s['decision']} {s['kind']}"] += 1
            continue
        frame = f"{s['job_id'][:8]}/{s['frame_clean_url'].rsplit('/', 1)[-1]}"
        if not (Path(a.review_frames) / frame).exists():
            stats["reviews left out: frame not found"] += 1
            continue
        video = video_of(s["frame_key"]) if s.get("frame_key") else video_slug(s["filename"])
        cs = ("test" if video in holdout_slugs or any(h in s["filename"] for h in holdout)
              else "val" if any(h in s["filename"] for h in val_videos) else "train")
        if cls == "not_pothole" and s["reason"] in skip_reasons and cs != "test":
            stats[f"reviews left out of {cs}: reason {s['reason']}"] += 1
            continue
        rows.append({"split": cs, "frame": frame, "root": "review", "stem": f"{s['job_id'][:8]}_{s['id'][:8]}",
                     "known_video": "1" if video in known_videos else "0",
                     "w": int(float(s["frame_width"])), "h": int(float(s["frame_height"])), "cls": cls,
                     "source": "review", "box": tuple(float(s[k]) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")),
                     "reason": s["reason"], "conf": s["conf"], "video": s["filename"][:40]})

    # ── cut the crops ──
    if out.exists():
        shutil.rmtree(out)
    if a.binary:
        for r in rows:
            if r["cls"] == "degraded_road":
                r["cls"] = "pothole"
    for sp in ("train", "val", "test"):
        for c in classes:
            (out / sp / c).mkdir(parents=True, exist_ok=True)
    roots = {"v3": v3, "review": Path(a.review_frames)}
    rows.sort(key=lambda r: (r["root"], r["frame"]))
    opened: tuple = (None, None)
    counts: Counter = Counter()
    per_reason: Counter = Counter()
    written = []
    for i, r in enumerate(rows):
        path = roots[r["root"]] / r["frame"]
        if opened[0] != path:
            try:
                with Image.open(path) as im:
                    opened = (path, im.convert("RGB"))
            except Exception as exc:
                stats[f"frames unreadable: {type(exc).__name__}"] += 1
                opened = (path, None)
        img = opened[1]
        if img is None:
            continue
        W, H = img.size
        x1, y1, x2, y2 = (int(round(v)) for v in r["box"])
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            stats["boxes left out: under 4 px"] += 1
            continue
        cb = square_crop_box(x1, y1, x2, y2, W, H, a.pad, a.min_side)
        crop = img.crop(cb)
        if max(crop.size) > a.max_side:
            crop = crop.resize((a.max_side, a.max_side), Image.BILINEAR)
        copies = 1
        if r["split"] == "train":
            copies = a.repeat_v3_false if r["source"] == "v3_false" else a.repeat_review if r["source"] == "review" else 1
        name = f"{r['source']}__{r['stem']}__{i:06d}"
        for k in range(copies):
            crop.save(out / r["split"] / r["cls"] / (name + (f"__c{k}" if k else "") + ".jpg"), quality=95)
        counts[(r["split"], r["cls"], r["source"])] += 1
        counts[(r["split"], r["cls"], "FILES")] += copies
        if r["cls"] == "not_pothole" and r["source"] in ("prod_rejected", "review"):
            per_reason[(r["source"], r["reason"] or "-")] += 1
        written.append({"file": f"{r['split']}/{r['cls']}/{name}.jpg", "split": r["split"], "cls": r["cls"],
                        "source": r["source"], "reason": r["reason"], "conf": r["conf"], "root": r["root"],
                        "frame": r["frame"], "x1": x1, "y1": y1, "x2": x2, "y2": y2, "w": W, "h": H,
                        "video": r.get("video", r["stem"].split("__")[0]), "copies": copies,
                        "known_video": r.get("known_video", "1")})
    with open(out / "crops.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(written[0]))
        wr.writeheader(); wr.writerows(written)
    review_videos: dict = {}
    for w in written:
        if w["source"] == "review":
            e = review_videos.setdefault(w["video"], {"split": w["split"], "in_detector_data": w["known_video"] == "1",
                                                      "real": 0, "false": 0})
            e["false" if w["cls"] == "not_pothole" else "real"] += 1
    report = {
        "classes": list(classes), "crop": {"square": True, "pad_ratio": a.pad, "min_side_px": a.min_side},
        "pred_conf": a.pred_conf, "holdout_videos": holdout, "val_videos": val_videos,
        "skip_reasons": sorted(skip_reasons), "skip_videos": skip_videos,
        "crops": {sp: {c: {src: counts[(sp, c, src)] for src in ("gt", "v3_match", "v3_false", "prod_rejected", "review", "FILES")
                           if counts[(sp, c, src)]} for c in classes} for sp in ("train", "val", "test")},
        "not_pothole_reasons": {f"{s}:{r}": n for (s, r), n in per_reason.most_common()},
        "review_videos": review_videos,
        "left_out": dict(stats),
    }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    held = {v: e for v, e in review_videos.items() if e["split"] == "test"}
    new = [v for v, e in held.items() if not e["in_detector_data"]]
    print(f"held-out reviewed videos: {len(held)}, of which new to the detector: {len(new)}"
          + ("" if len(new) == len(held) else
             "  <- the others are in dataset v3: their reviews do NOT measure a video no model has seen"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
