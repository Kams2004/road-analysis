"""Scores reviewed detections with one or more crop classifiers: P(road damage) per detection.

    python score_reviews.py --reviews /work/cls_v2/test_samples.csv --frames /work/cls_v2/review_frames \
        --videos Mint0426,Mint0437 --model b=/work/cls_v2/run4b:0.25 --model c=/work/cls_v2/run4c:0.5 --out scores.csv

A model is <name>=<run dir>:<crop pad ratio> (square crop, min side 48 - the rule of build_cls_v2.py). Every
decision is scored, the automatic ones too, so a new filter can be compared on ALL the detections of a batch."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_cls_v2 import square_crop_box  # noqa: E402

POSITIVE = ("pothole", "degraded_road")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviews", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--videos", default="", help="parts of the file names to keep (all when empty)")
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=224)
    a = ap.parse_args()
    from ultralytics import YOLO
    keep = [v for v in a.videos.split(",") if v]
    rows = [r for r in csv.DictReader(open(a.reviews)) if not keep or any(v in r["filename"] for v in keep)]
    out = [{"id": r["id"], "filename": r["filename"], "decision": r["decision"], "decided_by": r["decided_by"],
            "reason": r["reason"]} for r in rows]
    for spec in a.model:
        name, rest = spec.split("=", 1)
        run, pad = rest.rsplit(":", 1)
        model = YOLO(str(Path(run) / "train" / "weights" / "best.pt"))
        names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
        pos = [i for i, n in names.items() if n in POSITIVE]
        for i in range(0, len(rows), 64):
            crops = []
            for r in rows[i:i + 64]:
                p = Path(a.frames) / r["job_id"][:8] / r["frame_clean_url"].rsplit("/", 1)[-1]
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    x1, y1, x2, y2 = (int(round(float(r[k]))) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"))
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(im.width, x2), min(im.height, y2)
                    crops.append(im.crop(square_crop_box(x1, y1, x2, y2, im.width, im.height, float(pad), 48)))
            for o, res in zip(out[i:i + 64], model.predict(crops, imgsz=a.imgsz, device="cpu", verbose=False)):
                o[name] = round(min(1.0, float(sum(res.probs.data[j] for j in pos))), 4)
        print(name, "scored", len(rows), flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
