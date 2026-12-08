"""
Detector v4 dataset = dataset v3 (frames annotated completely in Label Studio) + the frames of the detections a
PERSON reviewed on the test instance, so the detector itself learns what a validator rejects (cracks, tyre marks,
road markings, patches, shadows ...) instead of leaving it to the crop filter.

A reviewed frame is NOT annotated completely: only the boxes the detector raised were judged. To train on it
without teaching mistakes:
  accepted / corrected (or rejected as a real but redundant sighting)  -> label (pothole | degraded_road)
  rejected by a person as a false detection                            -> left as it is: background (counter-example)
  anything nobody settled - automatic decisions, "too small" (a real hole, the width rule's business), unusable
  pictures, and every box detector v3 sees on the frame (conf >= --pred-conf) that matches no reviewed box
                                                                        -> painted grey: neither example nor
                                                                           counter-example
What v3 does not see at all on those frames stays background; the Label Studio frames keep teaching those.

--repeat-reasons gives more weight to the counter-examples of a rejection reason: a TRAIN frame holding one is
written that many times. Default `road_patch=3`: a pothole that was filled leaves a mark on the surface which the
detector keeps taking for a hole (asked by the validators on 1 Dec 2026).

Splits: reviewed videos named in --holdout are kept OUT (written to eval/frames.jsonl with the untouched frame,
for eval_det_v4.py); those in --val-videos go to val; --skip-videos are dropped; the rest is train. Dataset v3
keeps its own train / val / test (hard links, no copy).

    ./run.sh det4-build --holdout Mint0426,... --val-videos Mint0326,...     # writes /work/det_v4/data + data.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

NAMES = {"pothole": 0, "degraded_road": 1}
GREY = (114, 114, 114)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def cover(a, b) -> float:
    """Share of box a lying inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


def role_of(s: dict, skip_reasons: set[str]) -> str:
    """real | false | open (nobody settled it) for one reviewed detection."""
    if s["decided_by"] != "human":
        return "open"
    if s["decision"] in ("accepted", "corrected") or s["kind"] == "real_redundant":
        return "real"
    if s["decision"] == "rejected" and s["kind"] == "false_positive" and s["reason"] not in skip_reasons:
        return "false"
    return "open"


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v3", default="/work/data/v3")
    ap.add_argument("--weights", default="/work/v3/train/weights/best.pt", help="detector v3 (finds the open boxes)")
    ap.add_argument("--reviews", default="/work/cls_v2/test_samples_20261130.csv")
    ap.add_argument("--frames", default="/work/cls_v2/review_frames")
    ap.add_argument("--out", default="/work/det_v4/data")
    ap.add_argument("--holdout", default="", help="reviewed videos kept for the final check (parts of the file name)")
    ap.add_argument("--val-videos", default="")
    ap.add_argument("--skip-videos", default="")
    ap.add_argument("--skip-reasons", default="trop_petit")
    ap.add_argument("--pred-conf", type=float, default=0.15)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--grow", type=float, default=0.10, help="grey patches are this much larger than the box")
    ap.add_argument("--repeat-reasons", default="road_patch=3",
                    help="reason=copies[,reason=copies]: train frames with such a counter-example are repeated")
    ap.add_argument("--limit", type=int, default=0, help="first N reviewed frames only (smoke test)")
    a = ap.parse_args()

    out, v3, frames_dir = Path(a.out), Path(a.v3), Path(a.frames)
    parts = lambda x: [h for h in x.split(",") if h]                                    # noqa: E731
    holdout, val_videos, skip_videos = parts(a.holdout), parts(a.val_videos), parts(a.skip_videos)
    skip_reasons = set(parts(a.skip_reasons))
    repeat = {r.split("=")[0]: int(r.split("=")[1]) for r in parts(a.repeat_reasons)}
    stats: Counter = Counter()

    by_frame: dict[str, list[dict]] = defaultdict(list)
    for s in csv.DictReader(open(a.reviews)):
        if any(h in s["filename"] for h in skip_videos):
            stats["reviews left out: video skipped"] += 1
            continue
        by_frame[f"{s['job_id'][:8]}/{s['frame_clean_url'].rsplit('/', 1)[-1]}"].append(s)
    keys = sorted(by_frame)
    if a.limit:
        keys = keys[:a.limit]

    from ultralytics import YOLO
    model = YOLO(a.weights)
    preds: dict[str, list] = {}
    for i in range(0, len(keys), 32):
        chunk = [k for k in keys[i:i + 32] if (frames_dir / k).exists()]
        if not chunk:
            continue
        for k, res in zip(chunk, model.predict([str(frames_dir / k) for k in chunk], imgsz=a.imgsz, conf=a.pred_conf,
                                               device="cpu", verbose=False)):
            preds[k] = [tuple(map(float, b)) for b in res.boxes.xyxy.tolist()]
        if i % 640 == 0:
            print(f"detector v3 on reviewed frames: {i}/{len(keys)}", flush=True)

    if out.exists():
        shutil.rmtree(out)
    for sp in ("train", "val", "test"):
        for d in ("images", "labels"):
            (out / sp / d).mkdir(parents=True, exist_ok=True)
    (out.parent / "eval").mkdir(parents=True, exist_ok=True)

    # dataset v3 as it is (hard links)
    for sp in ("train", "val", "test"):
        for img in (v3 / sp / "images").iterdir():
            link(img, out / sp / "images" / img.name)
            lab = v3 / sp / "labels" / (img.stem + ".txt")
            if lab.exists():
                link(lab, out / sp / "labels" / lab.name)
            stats[f"v3 {sp} frames"] += 1

    eval_rows = []
    for k in keys:
        rows = by_frame[k]
        src = frames_dir / k
        if not src.exists():
            stats["reviewed frames left out: picture not found"] += 1
            continue
        name = rows[0]["filename"]
        box = lambda s: tuple(float(s[c]) for c in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"))   # noqa: E731
        judged = [(role_of(s, skip_reasons), box(s), s) for s in rows]
        if any(h in name for h in holdout):
            eval_rows.append({"frame": k, "video": name, "boxes": [
                {"role": r if r != "open" else ("small" if s["reason"] in skip_reasons and s["decided_by"] == "human"
                                                else "open"),
                 "box": b, "reason": s["reason"], "cls": s["cls"], "id": s["id"]} for r, b, s in judged]})
            stats["reviewed frames kept for the final check"] += 1
            continue
        real = [(b, s) for r, b, s in judged if r == "real"]
        false = [b for r, b, _ in judged if r == "false"]
        false_reasons = [s["reason"] for r, _, s in judged if r == "false"]
        if not real and not false:
            stats["reviewed frames left out: no decision by a person"] += 1
            continue
        grey = [b for r, b, _ in judged if r == "open"]
        for p in preds.get(k, ()):
            if all(iou(p, b) < 0.30 and cover(b, p) < 0.60 and cover(p, b) < 0.60 for _, b, _ in judged):
                grey.append(p)
                stats["boxes of detector v3 nobody reviewed: painted grey"] += 1
        with Image.open(src) as im:
            im = im.convert("RGB")
        W, H = im.size
        draw = ImageDraw.Draw(im)
        for g in grey:
            if any(iou(g, b) > 0.10 for b, _ in real):          # never paint over a validated hole
                stats["grey patches skipped: on a validated box"] += 1
                continue
            gw, gh = (g[2] - g[0]) * a.grow, (g[3] - g[1]) * a.grow
            draw.rectangle([max(0, g[0] - gw), max(0, g[1] - gh), min(W, g[2] + gw), min(H, g[3] + gh)], fill=GREY)
        lines = []
        for b, s in real:
            x1, y1, x2, y2 = max(0.0, b[0]), max(0.0, b[1]), min(float(W), b[2]), min(float(H), b[3])
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            cls = NAMES.get(s["cls"], 0)
            lines.append(f"{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            stats[f"review labels {('degraded_road' if cls else 'pothole')}"] += 1
        sp = "val" if any(h in name for h in val_videos) else "train"
        stem = "rev_" + k.replace("/", "_").rsplit(".", 1)[0]
        im.save(out / sp / "images" / (stem + ".jpg"), quality=95)
        (out / sp / "labels" / (stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        stats[f"review {sp} frames"] += 1
        stats[f"review {sp} frames with a validated box"] += bool(lines)
        stats[f"review {sp} counter-example boxes"] += len(false)
        for reason in false_reasons:
            stats[f"review {sp} counter-examples: {reason or '-'}"] += 1
        copies = max([repeat.get(r, 1) for r in false_reasons] or [1]) if sp == "train" else 1
        for n in range(1, copies):
            link(out / sp / "images" / (stem + ".jpg"), out / sp / "images" / f"{stem}__c{n}.jpg")
            link(out / sp / "labels" / (stem + ".txt"), out / sp / "labels" / f"{stem}__c{n}.txt")
            stats["review train frames repeated (weighted reasons)"] += 1

    with open(out.parent / "eval" / "frames.jsonl", "w") as f:
        for r in eval_rows:
            f.write(json.dumps(r) + "\n")
    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        "names:\n  0: pothole\n  1: degraded_road\nnc: 2\n")
    report = {"holdout_videos": holdout, "val_videos": val_videos, "skip_videos": skip_videos,
              "pred_conf": a.pred_conf, "repeat_reasons": repeat, "counts": dict(sorted(stats.items()))}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
