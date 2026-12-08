#!/usr/bin/env python3
"""
Parked vehicles — TRIAL of a picture classifier fed by the validators' decisions. Nothing is installed.

Question answered: can a classifier that looks at the vehicle and the ground between it and our lane tell
  real      a vehicle standing on the road or on its edge (validated)
  moving    a vehicle in traffic (rejected "moving vehicle")
  off_road  a vehicle parked away from the road, no danger (rejected "not road-side" / "off the road")
apart on videos it has never seen?  The rules' own measurements cannot (lateral offset, range, closing ratio …:
off-road AUC 0.82, moving 0.65 with whole videos held out).

Input  /work/pv/pv_data.json   one row per reviewed parked_vehicle detection (label, box, measurements, video)
       /work/pv/frames/<id>.jpg its clean frame
Method 5 folds, whole videos held out (the same recording on production and on the test instance = one video);
       YOLOv8s-cls from ImageNet, the LAST epoch's weights of each fold score its held-out videos (no selection
       on them). No horizontal flip: the side of the road means something.
Output /work/pv/trial/result.json  (AUC, what a threshold removes while keeping 98 / 95 / 90 % of the real ones),
       /work/pv/trial/oof.csv      (every detection with its held-out probabilities)
E-mails (pothole/.env): start, each fold, end.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/app")
CLASSES = ("real", "moving", "off_road")
LABEL = {"ok": "real", "moving": "moving", "offroad": "off_road"}
REPEAT = {"real": 1, "moving": 2, "off_road": 6}          # training copies per picture (76 off-road for 754 real)


def view(im: np.ndarray, box, size: int = 224) -> np.ndarray:
    """The vehicle with the ground around it: 1.5 box widths towards the middle of the picture (our lane, the road
    edge in between), 0.7 outwards, from just above the roof to 0.8 box heights below the wheels."""
    h, w = im.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    inward_left = (x1 + x2) / 2 > w / 2                    # vehicle on the right: the road is on its left
    xa = x1 - (1.5 if inward_left else 0.7) * bw
    xb = x2 + (0.7 if inward_left else 1.5) * bw
    ya, yb = y1 - 0.3 * bh, y2 + 0.8 * bh
    xa, xb, ya, yb = int(max(0, xa)), int(min(w, xb)), int(max(0, ya)), int(min(h, yb))
    return cv2.resize(im[ya:yb, xa:xb], (size, size), interpolation=cv2.INTER_AREA)


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    s = np.r_[pos, neg]
    order = np.argsort(s, kind="mergesort")
    rank = np.empty(len(s))
    rank[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                                   # ties share their mean rank
        m = s == v
        if m.sum() > 1:
            rank[m] = rank[m].mean()
    return float((rank[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def removed(bad, real, keep: float) -> float:
    """Share of `bad` scores above the threshold that keeps `keep` of the real ones (score = 1 - P(real))."""
    if not len(bad) or not len(real):
        return float("nan")
    return float(np.mean(np.asarray(bad) > np.quantile(np.asarray(real), keep)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="/work/pv")
    ap.add_argument("--out", default="/work/pv/trial")
    ap.add_argument("--base", default="/work/pv/yolov8s-cls.pt")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: this many detections only")
    ap.add_argument("--no-mail", action="store_true")
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    notifier = None
    if not a.no_mail:
        try:
            from pothole.common.notify import Notifier, kv_table
            notifier = Notifier(log_path=out / "notifications.log")
        except Exception as exc:                              # the trial runs without e-mail rather than not at all
            print("no e-mail:", exc, flush=True)

    def mail(subject: str, rows: dict) -> None:
        print("MAIL", subject, json.dumps(rows), flush=True)
        if notifier is not None:
            try:
                text, html = kv_table(rows, "Parked vehicles - picture classifier trial (nothing is installed)")
                notifier.send(subject, text, html)
            except Exception as exc:
                print("mail failed:", exc, flush=True)

    rows = [r for r in json.loads((work / "pv_data.json").read_text()) if r.get("y") in LABEL
            and (work / "frames" / f"{r['id']}.jpg").exists()]
    if a.limit:
        rows = rows[:: max(1, len(rows) // a.limit)]
    crops = out / "crops"
    crops.mkdir(exist_ok=True)
    for r in rows:
        dst = crops / f"{r['id']}.jpg"
        if not dst.exists():
            cv2.imwrite(str(dst), view(cv2.imread(str(work / "frames" / f"{r['id']}.jpg")), r["box"], a.imgsz),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
    videos = sorted({r["file"][:24] for r in rows})
    order = np.random.RandomState(0).permutation(len(videos))
    fold_of = {videos[v]: i % a.folds for i, v in enumerate(order)}
    counts = {c: sum(1 for r in rows if LABEL[r["y"]] == c) for c in CLASSES}
    mail("started", {"detections reviewed by people": len(rows), **counts, "videos": len(videos), "folds": a.folds,
                     "epochs per fold": a.epochs, "what it is": "a trial: whole videos held out, nothing installed"})

    oof: dict[str, list[float]] = {}
    t0 = time.time()
    for k in range(a.folds):
        fold = out / f"fold{k}"
        done = fold / "probs.json"
        if done.exists():
            oof.update(json.loads(done.read_text()))
            continue
        data = fold / "data"
        shutil.rmtree(data, ignore_errors=True)
        held = [r for r in rows if fold_of[r["file"][:24]] == k]
        for split in ("train", "val"):
            for c in CLASSES:
                (data / split / c).mkdir(parents=True, exist_ok=True)
        for r in rows:
            c = LABEL[r["y"]]
            src = crops / f"{r['id']}.jpg"
            if fold_of[r["file"][:24]] == k:
                os.symlink(src, data / "val" / c / f"{r['id']}.jpg")
            else:
                for n in range(REPEAT[c]):
                    os.symlink(src, data / "train" / c / f"{r['id']}_{n}.jpg")
        model = YOLO(a.base)
        model.train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers, device="cpu",
                    project=str(out), name=f"fold{k}/run", exist_ok=True, patience=a.epochs, verbose=False, plots=False,
                    fliplr=0.0, flipud=0.0, degrees=0.0, scale=0.15, translate=0.05, hsv_h=0.01, hsv_s=0.4, hsv_v=0.3,
                    erasing=0.1, auto_augment=None, seed=k)
        last = YOLO(str(out / f"fold{k}" / "run" / "weights" / "last.pt"))
        names = last.names if isinstance(last.names, dict) else dict(enumerate(last.names))
        idx = {n: i for i, n in names.items()}
        probs: dict[str, list[float]] = {}
        for i in range(0, len(held), 64):
            chunk = held[i:i + 64]
            for r, res in zip(chunk, last.predict([str(crops / f"{r['id']}.jpg") for r in chunk], imgsz=a.imgsz,
                                                  device="cpu", verbose=False)):
                probs[r["id"]] = [round(float(res.probs.data[idx[c]]), 5) for c in CLASSES]
        done.write_text(json.dumps(probs))
        oof.update(probs)
        shutil.rmtree(data, ignore_errors=True)
        left = (time.time() - t0) / (k + 1) * (a.folds - k - 1)
        mail(f"fold {k + 1}/{a.folds} done", {"held-out detections scored": len(probs),
                                              "ends around": time.strftime("%a %d %b %H:%M", time.localtime(time.time() + left))})

    scored = [r for r in rows if r["id"] in oof]
    bad = {r["id"]: 1.0 - oof[r["id"]][0] for r in scored}       # 1 - P(real)
    by = {c: [r for r in scored if LABEL[r["y"]] == c] for c in CLASSES}
    result: dict = {"detections": len(scored), **{c: len(v) for c, v in by.items()}, "videos": len(videos)}
    real_bad = [bad[r["id"]] for r in by["real"]]
    for c, col in (("off_road", 2), ("moving", 1)):
        own = [oof[r["id"]][col] for r in by[c]]
        result[c] = {
            "auc_own_probability": round(auc(own, [oof[r["id"]][col] for r in by["real"]]), 4),
            "auc_not_real": round(auc([bad[r["id"]] for r in by[c]], real_bad), 4),
            **{f"removed_keeping_{int(q * 100)}pct_real": round(removed([bad[r["id"]] for r in by[c]], real_bad, q), 3)
               for q in (0.98, 0.95, 0.90, 0.80)},
        }
    result["baseline_measurements"] = {"off_road_auc": 0.82, "moving_auc": 0.65,
                                       "off_road_removed_keeping_95pct_real": 0.29, "moving_removed_keeping_95pct_real": 0.06}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    with (out / "oof.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "video", "p_real", "p_moving", "p_off_road"])
        for r in scored:
            w.writerow([r["id"], LABEL[r["y"]], r["file"], *oof[r["id"]]])
    print("RESULT", json.dumps(result), flush=True)
    mail("finished", {
        "off-road: AUC (measurements alone: 0.82)": result["off_road"]["auc_not_real"],
        "off-road removed, 95 % of the real ones kept (measurements: 29 %)": f"{result['off_road']['removed_keeping_95pct_real']:.0%}",
        "moving: AUC (measurements alone: 0.65)": result["moving"]["auc_not_real"],
        "moving removed, 95 % of the real ones kept (measurements: 6 %)": f"{result['moving']['removed_keeping_95pct_real']:.0%}",
        "installed": "nothing - this was a trial on held-out videos",
        "duration": f"{(time.time() - t0) / 60:.0f} min"})
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
