"""
Pothole detector v2: two classes (0 pothole, 1 degraded_road) fine-tuned on the Cameroon dashcam frames
reviewed in the platform's Label Studio, then compared with the production detector on the same TEST split.

Dataset: ai/training/pothole-dataset
    python -m potholeds server-ls-pull <export>.json --type pothole
    python -m potholeds export <export>.json --type pothole --classes pothole,degraded_road --out work/export/v2

Train (GPU, venv of README §8), resumable with --resume:
    python scripts/train_v2.py train --data ../pothole-dataset/work/export/v2/data.yaml \
        --base ../../models/model_pothole.pt --out work/v2
    python scripts/train_v2.py compare --data ../pothole-dataset/work/export/v2/data.yaml \
        --new work/v2/train/weights/best.pt --old ../../models/model_pothole.pt --out work/v2

The production model has one class (pothole): it is evaluated on a copy of the TEST split keeping only the
pothole boxes; the new model on the full TEST split (per-class figures) and on that same pothole-only copy
(its pothole predictions only), so the pothole figures compare like with like. Results: <out>/compare.json.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def train(a) -> None:
    from ultralytics import YOLO
    out = Path(a.out).resolve()
    last = out / "train" / "weights" / "last.pt"
    if a.resume and last.exists():
        YOLO(str(last)).train(resume=True)
        return
    model = YOLO(a.base)
    model.train(
        data=str(Path(a.data).resolve()), epochs=a.epochs, patience=a.patience, imgsz=a.imgsz, batch=a.batch,
        device=a.device, workers=a.workers, project=str(out), name="train", exist_ok=True,
        optimizer="SGD", lr0=a.lr0, lrf=0.1, warmup_epochs=2, cos_lr=True,
        # dashcam framing: no vertical flips, mild colour changes, zoom for close potholes
        scale=0.6, translate=0.1, fliplr=0.5, flipud=0.0, mosaic=1.0, close_mosaic=10, mixup=0.0,
        hsv_h=0.01, hsv_s=0.5, hsv_v=0.35, seed=42, deterministic=False, plots=True, verbose=True,
        amp=a.amp,                       # off on Pascal (GTX 10xx): half precision is slower there
    )


def _pothole_only(data_yaml: Path, dst: Path) -> Path:
    """TEST split with only the class-0 (pothole) boxes, as a 1-class dataset."""
    import yaml
    d = yaml.safe_load(data_yaml.read_text())
    root = Path(d.get("path") or data_yaml.parent)
    src_img, src_lab = root / d["test"], root / d["test"].replace("images", "labels")
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "images").mkdir(parents=True)
    (dst / "labels").mkdir(parents=True)
    for im in src_img.iterdir():
        os.symlink(im.resolve(), dst / "images" / im.name)
        lab = src_lab / (im.stem + ".txt")
        lines = [l for l in (lab.read_text().splitlines() if lab.exists() else []) if l.split()[:1] == ["0"]]
        (dst / "labels" / (im.stem + ".txt")).write_text("".join(l + "\n" for l in lines))
    y = dst / "data.yaml"
    y.write_text(f"path: {dst}\ntrain: images\nval: images\ntest: images\nnames:\n  0: pothole\nnc: 1\n")
    return y


def _metrics(r, names) -> dict:
    out = {"precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
           "mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4), "per_class": {}}
    for i, c in enumerate(r.box.ap_class_index):
        p, rc, ap50, ap = r.box.class_result(i)
        out["per_class"][names[int(c)]] = {"precision": round(float(p), 4), "recall": round(float(rc), 4),
                                           "mAP50": round(float(ap50), 4), "mAP50_95": round(float(ap), 4)}
    return out


def compare(a) -> None:
    from ultralytics import YOLO
    out = Path(a.out).resolve()
    data = Path(a.data).resolve()
    pot = _pothole_only(data, out / "test_pothole_only")
    res = {}
    new = YOLO(a.new)
    r = new.val(data=str(data), split="test", imgsz=a.imgsz, batch=a.batch, device=a.device, conf=0.001,
                project=str(out), name="val_new", exist_ok=True, plots=True)
    res["new_on_test"] = _metrics(r, new.names)
    r = new.val(data=str(pot), split="test", imgsz=a.imgsz, batch=a.batch, device=a.device, conf=0.001, classes=[0],
                project=str(out), name="val_new_pothole", exist_ok=True, plots=False)
    res["new_pothole_only"] = _metrics(r, {0: "pothole", 1: "degraded_road"})
    old = YOLO(a.old)
    r = old.val(data=str(pot), split="test", imgsz=a.imgsz, batch=a.batch, device=a.device, conf=0.001,
                classes=[0] if len(old.names) > 1 else None,       # a two-class start model (v3): potholes only
                project=str(out), name="val_old_pothole", exist_ok=True, plots=False)
    res["old_pothole_only"] = _metrics(r, old.names)
    (out / "compare.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--base", required=True)
    t.add_argument("--out", default="work/v2")
    t.add_argument("--epochs", type=int, default=80)
    t.add_argument("--patience", type=int, default=15)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--lr0", type=float, default=0.003)
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--device", default="0")
    t.add_argument("--resume", action="store_true")
    t.add_argument("--amp", action="store_true", help="mixed precision (only on Turing / RTX and newer GPUs)")
    c = sub.add_parser("compare")
    c.add_argument("--data", required=True)
    c.add_argument("--new", required=True)
    c.add_argument("--old", required=True)
    c.add_argument("--out", default="work/v2")
    c.add_argument("--imgsz", type=int, default=640)
    c.add_argument("--batch", type=int, default=16)
    c.add_argument("--device", default="0")
    a = ap.parse_args()
    (train if a.cmd == "train" else compare)(a)


if __name__ == "__main__":
    main()
