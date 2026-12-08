"""
Detectors on the reviewed frames kept out of training (build_det_v4.py -> eval/frames.jsonl), judged with the
validators' decisions: of the boxes a person accepted, how many does the detector still raise - and of the boxes a
person rejected, how many does it still raise. A detector's score for a reviewed box is the confidence of its own
box at that place (IoU >= 0.30), 0 when it raises nothing there.

Read the figures with this in mind: the reviewed boxes were all raised by detector v3, so v3 "finds" every one of
them by construction; what counts is how many REJECTED boxes are gone for the same share of ACCEPTED boxes kept.

    ./run.sh det4-eval --model v3=/work/v3/train/weights/best.pt --model v4=/work/det_v4/run/train/weights/best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def curve(pos: list[float], neg: list[float]) -> dict:
    out: dict = {"accepted": len(pos), "rejected": len(neg)}
    if not pos or not neg:
        return out
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    out["auc"] = round(wins / (len(pos) * len(neg)), 4)
    sp = sorted(pos)
    for keep in (0.97, 0.95, 0.90, 0.85):
        k = int((1.0 - keep) * len(sp))
        t = sp[k - 1] if k > 0 else -1.0
        out[f"keep{int(keep * 100)}"] = {"conf": round(max(0.0, t), 4),
                                         "accepted_kept": round(sum(p > t for p in pos) / len(pos), 4),
                                         "rejected_gone": round(sum(n <= t for n in neg) / len(neg), 4)}
    for c in (0.25, 0.35, 0.50):
        out[f"at_{c}"] = {"accepted_kept": round(sum(p >= c for p in pos) / len(pos), 4),
                          "rejected_gone": round(sum(n < c for n in neg) / len(neg), 4)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", default="/work/det_v4/eval/frames.jsonl")
    ap.add_argument("--frames", default="/work/cls_v2/review_frames")
    ap.add_argument("--model", action="append", required=True, help="<name>=<weights>")
    ap.add_argument("--out", default="/work/det_v4/eval/result.json")
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    from ultralytics import YOLO
    rows = [json.loads(l) for l in open(a.eval)]
    result: dict = {"frames": len(rows)}
    scores: dict = {}
    for spec in a.model:
        name, w = spec.split("=", 1)
        model = YOLO(w)
        pos, neg, small, by_reason, extra = [], [], [], {}, 0
        per_box = {}
        for i in range(0, len(rows), 32):
            chunk = rows[i:i + 32]
            for r, res in zip(chunk, model.predict([str(Path(a.frames) / r["frame"]) for r in chunk], imgsz=a.imgsz,
                                                   conf=0.05, device="cpu", verbose=False)):
                boxes = [(tuple(map(float, b)), float(c)) for b, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())]
                used = set()
                for jb in r["boxes"]:
                    best, bi = 0.0, None
                    for j, (b, c) in enumerate(boxes):
                        if iou(b, jb["box"]) >= 0.30 and c > best:
                            best, bi = c, j
                    if bi is not None:
                        used.add(bi)
                    per_box[jb["id"]] = round(best, 4)
                    if jb["role"] == "real":
                        pos.append(best)
                    elif jb["role"] == "false":
                        neg.append(best)
                        by_reason.setdefault(jb["reason"] or "-", []).append(best)
                    elif jb["role"] == "small":
                        small.append(best)
                extra += sum(1 for j, (b, c) in enumerate(boxes) if j not in used and c >= 0.25
                             and all(iou(b, jb["box"]) < 0.10 for jb in r["boxes"]))
        scores[name] = per_box
        result[name] = {**curve(pos, neg),
                        "too_small_still_raised_at_0.25": f"{sum(s >= 0.25 for s in small)}/{len(small)}",
                        "other_boxes_at_0.25_nobody_reviewed": extra,
                        "rejected_still_raised_at_0.25_by_reason": {k: f"{sum(x >= 0.25 for x in v)}/{len(v)}"
                                                                    for k, v in sorted(by_reason.items(), key=lambda kv: -len(kv[1]))}}
        print(name, json.dumps(result[name], indent=1), flush=True)
    Path(a.out).write_text(json.dumps({"result": result, "scores": scores}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
