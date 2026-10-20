"""Two-stage inference: sign detector + sign-type classifier on an image, a folder or a video.

  python -m signs.inference.predict SOURCE --det models/signs_det_v1.pt --cls models/signs_cls_v1.pt
                                    [--out DIR] [--every 10] [--conf 0.05] [--mode automatic|assisted]
Thresholds come from the model cards next to the weights (<weights>.json); crops follow the classifier card's
crop_pad_ratio exactly like the API; names come from the card labels (taxonomy). Writes annotated images/video
and one JSON per input: every box with det_class, det_conf, code, name_fr, name_en, family, cls_p, top5, decision.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..classification.cropping import padded_crop
from ..common import IMG_EXTS
from ..evaluation.policy import decide

LOG = logging.getLogger("signs.predict")
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
COLORS = {"auto_accept": (30, 160, 60), "review": (255, 160, 0), "auto_reject": (120, 120, 120)}


def load_card(weights: str | Path) -> dict:
    p = Path(weights).with_suffix(".json")
    if p.exists():
        return json.loads(p.read_text())
    LOG.warning("no model card %s - using neutral thresholds", p)
    return {"thresholds": {"auto_accept": 0.9, "auto_reject": 0.1}, "imgsz": None}


class TwoStage:
    def __init__(self, det_w: str, cls_w: str | None, conf: float | None = None, mode: str = "automatic"):
        from ultralytics import YOLO

        self.mode = mode
        self.det = YOLO(det_w)
        self.det_card = load_card(det_w)
        self.det_thr = self.det_card["thresholds"]
        self.det_names = [self.det.names[i] for i in range(len(self.det.names))]
        rej = [float(v.get("auto_reject", 0.05)) for v in (self.det_thr.get("per_class") or {}).values()]
        self.conf = conf if conf is not None else min([0.05, float(self.det_thr.get("auto_reject", 0.05)) or 0.05]
                                                      + [r for r in rej if r > 0])
        self.imgsz = self.det_card.get("imgsz") or 960
        self.cls = YOLO(cls_w) if cls_w else None
        self.cls_card = load_card(cls_w) if cls_w else {}
        self.cls_thr = self.cls_card.get("thresholds") if cls_w else None
        self.pad = float(self.cls_card.get("crop_pad_ratio", 0.15))
        self.cls_imgsz = self.cls_card.get("imgsz") or 96
        self.labels = self.cls_card.get("labels", {})
        self.cls_names = [self.cls.names[i] for i in range(len(self.cls.names))] if self.cls else []
        self.unknown = (self.cls_thr or {}).get("unknown_class", "unknown_sign")

    def __call__(self, img: Image.Image) -> list[dict]:
        img = img.convert("RGB")
        r = self.det.predict(img, conf=self.conf, imgsz=self.imgsz, device="cpu", verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        dcls = r.boxes.cls.cpu().numpy().astype(int)
        probs = None
        if self.cls is not None:
            crops = [padded_crop(img, b, self.pad) for b in xyxy]
            probs = [x.probs.data.cpu().numpy() for x in
                     self.cls.predict(crops, imgsz=self.cls_imgsz, device="cpu", verbose=False)]
        out = []
        for i, (b, c, k) in enumerate(zip(xyxy, conf, dcls)):
            det_cls = self.det_names[k]
            code = p = None
            top5 = []
            if probs is not None:
                pr = probs[i]
                order = np.argsort(-pr)[:5]
                code, p = self.cls_names[order[0]], float(pr[order[0]])
                top5 = [{"code": self.cls_names[j], "p": round(float(pr[j]), 4)} for j in order]
            d = decide(det_cls, float(c), code, p, self.det_thr, self.cls_thr, self.mode, self.unknown)
            fin = d["code"]
            lab = self.labels.get(fin or "", {})
            out.append({"xyxy": [round(float(v), 1) for v in b], "det_class": det_cls, "det_conf": round(float(c), 4),
                        "code": fin, "name_fr": lab.get("fr", fin), "name_en": lab.get("en", fin),
                        "family": lab.get("family"), "cls_top1": code,
                        "cls_p": None if p is None else round(p, 4), "top5": top5,
                        "decision": d["decision"], "reason": d["reason"]})
        return out


def draw(img: Image.Image, dets: list[dict], show_rejected: bool = True) -> Image.Image:
    img = img.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    lw = max(2, round(max(img.size) / 500))
    for x in dets:
        if x["decision"] == "auto_reject" and not show_rejected:
            continue
        col = COLORS[x["decision"]]
        x0, y0, x1, y1 = x["xyxy"]
        d.rectangle((x0, y0, x1, y1), outline=col, width=lw)
        label = f"{x['code'] or x['det_class']} {x['decision']} d{x['det_conf']:.2f}" + \
                (f" c{x['cls_p']:.2f}" if x["cls_p"] is not None else "")
        tw = d.textlength(label)
        d.rectangle((x0, max(0, y0 - 14), x0 + tw + 6, y0), fill=col)
        d.text((x0 + 3, max(0, y0 - 13)), label, fill=(255, 255, 255))
    return img


def summarize(dets: list[dict]) -> dict:
    s = {"auto_accept": 0, "review": 0, "auto_reject": 0}
    for x in dets:
        s[x["decision"]] += 1
    return s


def predict_image(ts: TwoStage, src: Path, out: Path, show_rejected: bool) -> dict:
    with Image.open(src) as im:
        im = im.convert("RGB")
    dets = ts(im)
    draw(im, dets, show_rejected).save(out / f"{src.stem}_pred.jpg", quality=92)
    res = {"source": str(src), "size": list(im.size), "detections": dets, "summary": summarize(dets)}
    (out / f"{src.stem}_pred.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def predict_video(ts: TwoStage, src: Path, out: Path, every: int, show_rejected: bool) -> dict:
    import cv2

    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vw = cv2.VideoWriter(str(out / f"{src.stem}_pred.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                         max(1.0, fps / every), (W, H))
    frames, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            dets = ts(im)
            vw.write(cv2.cvtColor(np.asarray(draw(im, dets, show_rejected)), cv2.COLOR_RGB2BGR))
            frames.append({"frame": i, "t": round(i / fps, 2), "detections": dets, "summary": summarize(dets)})
        i += 1
    cap.release()
    vw.release()
    res = {"source": str(src), "fps": fps, "every": every, "frames": frames,
           "summary": summarize([d for f in frames for d in f["detections"]])}
    (out / f"{src.stem}_pred.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--det", required=True)
    ap.add_argument("--cls", default=None, help="classifier weights (omit for detector-only)")
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--every", type=int, default=10, help="video: process every N-th frame")
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--hide-rejected", action="store_true")
    ap.add_argument("--mode", choices=["automatic", "assisted"], default="automatic")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        from ..common import cap_threads

        cap_threads({"resources": {"torch_threads": 6}})
    except Exception:  # noqa: BLE001
        pass
    ts = TwoStage(a.det, a.cls, a.conf, a.mode)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(a.source)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS | VID_EXTS) if src.is_dir() else [src]
    for f in files:
        r = (predict_video(ts, f, out, max(1, a.every), not a.hide_rejected) if f.suffix.lower() in VID_EXTS
             else predict_image(ts, f, out, not a.hide_rejected))
        print(f"{f.name}: {r['summary']}")
    print(f"outputs in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
