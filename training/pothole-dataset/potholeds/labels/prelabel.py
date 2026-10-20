"""`prelabel`: pre-annotations for the extracted frames (container side).

Outputs (work/prelabel/):
  yolo/<stem>.txt               kept boxes, class 0 = pothole (empty file = no box)
  labelstudio_tasks.json        Label Studio import: one task per frame with "predictions"
  boxes.csv                     every kept box with det_conf and classifier P
  prelabel_summary.json
"""
from __future__ import annotations

import logging
from pathlib import Path

from ..common.io import read_csv, write_csv, write_json
from ..detect.models import PotholeModels, kept
from .convert import ls_prediction, xyxy_to_yolo, yolo_line

LOG = logging.getLogger("potholeds.prelabel")
LS_PREFIX = "/data/local-files/?d=frames/"


def task_for(row: dict, boxes: list[dict], W: int, H: int, model_version: str) -> dict:
    zone = row["seg"] if row["kind"] == "zone" else None
    gps = f"{float(row['lat']):.5f}, {float(row['lon']):.5f}" if row.get("lat") not in (None, "") else "no GPS"
    info = (f"{row['video']}  t={float(row['t']):.1f}s  {row['kind']}{' ' + str(zone) if zone else ''}  {gps}"
            f"  | prelabel: {len(boxes)} box(es)" + (" P=" + ",".join(f"{b['p']:.2f}" for b in boxes) if boxes else ""))
    return {"data": {"image": LS_PREFIX + row["file"], "stem": row["stem"], "video": row["video"],
                     "video_id": row["video_id"], "t": float(row["t"]), "kind": row["kind"], "zone": zone,
                     "lat": row.get("lat") or None, "lon": row.get("lon") or None, "info": info},
            "predictions": [ls_prediction(boxes, W, H, model_version)] if boxes else []}


def run(work: Path, models: PotholeModels) -> dict:
    import cv2

    fdir, out = work / "frames", work / "prelabel"
    rows = read_csv(fdir / "frames.csv")
    (out / "yolo").mkdir(parents=True, exist_ok=True)
    for p in (out / "yolo").glob("*.txt"):
        p.unlink()
    tasks, box_rows = [], []
    stats = {"frames": 0, "frames_with_boxes": 0, "boxes": 0, "zone_frames": 0, "zone_frames_with_boxes": 0,
             "negative_frames": 0, "negative_frames_with_boxes": 0, "rejected_boxes": {}}
    for i, row in enumerate(rows, 1):
        img = cv2.imread(str(fdir / row["file"]))
        if img is None:
            LOG.warning("unreadable %s", row["file"])
            continue
        H, W = img.shape[:2]
        allb = models.analyze(img)
        kb = kept(allb)
        for b in allb:
            if b["decision"] != "kept":
                stats["rejected_boxes"][b["decision"]] = stats["rejected_boxes"].get(b["decision"], 0) + 1
        (out / "yolo" / f"{row['stem']}.txt").write_text(
            "".join(yolo_line(0, xyxy_to_yolo(b["x1"], b["y1"], b["x2"], b["y2"], W, H)) + "\n" for b in kb))
        tasks.append(task_for(row, kb, W, H, models.version))
        for b in kb:
            box_rows.append({"stem": row["stem"], "kind": row["kind"], **{k: b[k] for k in ("x1", "y1", "x2", "y2", "conf", "p")}})
        k = "zone" if row["kind"] == "zone" else "negative"
        stats["frames"] += 1
        stats[f"{k}_frames"] += 1
        if kb:
            stats["frames_with_boxes"] += 1
            stats[f"{k}_frames_with_boxes"] += 1
        stats["boxes"] += len(kb)
        if i % 50 == 0:
            LOG.info("prelabel %d/%d", i, len(rows))
    write_json(out / "labelstudio_tasks.json", tasks)
    write_csv(out / "boxes.csv", box_rows, ["stem", "kind", "x1", "y1", "x2", "y2", "conf", "p"])
    stats.update(model_version=models.version, rules=models.rules.to_dict())
    write_json(out / "prelabel_summary.json", stats)
    LOG.info("prelabel: %s", stats)
    return stats
