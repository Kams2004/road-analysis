"""Two-stage inference: detector + crop classifier on an image, a folder or a video.

  python -m pothole.inference.predict --det models/pothole_det_v1.pt --cls models/pothole_cls_v1.pt SOURCE [--out DIR]
                            [--every 10] [--conf 0.05]
Thresholds come from the model cards next to the weights (<weights>.json); crops follow the classifier card's
crop_pad_ratio / crop_pad_px exactly like the API. Writes annotated images/video
and one JSON per input with every box: det_conf, cls_p, decision (auto_accept | review | auto_reject).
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

LOG = logging.getLogger("pothole.predict")
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
COLORS = {"auto_accept": (220, 30, 30), "review": (255, 160, 0), "auto_reject": (120, 120, 120)}


def load_card(weights: str | Path) -> dict:
    p = Path(weights).with_suffix(".json")
    if p.exists():
        return json.loads(p.read_text())
    LOG.warning("no model card %s - using neutral thresholds", p)
    return {"thresholds": {"auto_accept": 0.9, "auto_reject": 0.1}, "imgsz": None}


class TwoStage:
    def __init__(self, det_w: str, cls_w: str, conf: float | None = None, mode: str = "automatic"):
        self.mode = mode
        from ultralytics import YOLO

        self.det, self.cls = YOLO(det_w), YOLO(cls_w)
        self.det_card, self.cls_card = load_card(det_w), load_card(cls_w)
        self.det_thr, self.cls_thr = self.det_card["thresholds"], self.cls_card["thresholds"]
        self.conf = conf if conf is not None else min(0.05, float(self.det_thr["auto_reject"]) or 0.05)
        self.imgsz = self.det_card.get("imgsz") or 640
        # same crop rule as the API: card crop_pad_ratio, else crop_pad_px, else 20 px
        self.pad_ratio = self.cls_card.get("crop_pad_ratio")
        self.pad_px = self.cls_card.get("crop_pad_px")
        if self.pad_px is None:
            self.pad_px = 20
        self.cls_imgsz = self.cls_card.get("imgsz") or 224
        names = {v: k for k, v in self.cls.names.items()}
        self.pi = names["pothole"]

    def _crop(self, img: Image.Image, b) -> Image.Image:
        if self.pad_ratio is not None:
            return padded_crop(img, b, float(self.pad_ratio))
        return _crop_px(img, b, int(self.pad_px))

    def __call__(self, img: Image.Image) -> list[dict]:
        img = img.convert("RGB")
        r = self.det.predict(img, conf=self.conf, imgsz=self.imgsz, device="cpu", verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        crops = [self._crop(img, b) for b in xyxy]
        probs = [float(x.probs.data[self.pi])
                 for x in self.cls.predict(crops, imgsz=self.cls_imgsz, device="cpu", verbose=False)]
        out = []
        for b, c, p in zip(xyxy, conf, probs):
            out.append({"xyxy": [round(float(v), 1) for v in b], "det_conf": round(float(c), 4),
                        "cls_p": round(p, 4), "decision": decide(float(c), p, self.det_thr, self.cls_thr, self.mode)})
        return out


def _crop_px(img: Image.Image, b, pad: int) -> Image.Image:
    W, H = img.size
    x1, y1, x2, y2 = (int(v) for v in b[:4])
    return img.crop((max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)))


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
        label = f"{x['decision']} det {x['det_conf']:.2f} cls {x['cls_p']:.2f}"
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
    (out / f"{src.stem}_pred.json").write_text(json.dumps(res, indent=2))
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
    (out / f"{src.stem}_pred.json").write_text(json.dumps(res, indent=2))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--det", required=True)
    ap.add_argument("--cls", required=True)
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--every", type=int, default=10, help="video: process every N-th frame")
    ap.add_argument("--conf", type=float, default=None, help="detector conf floor (default min(0.05, card reject))")
    ap.add_argument("--hide-rejected", action="store_true")
    ap.add_argument("--mode", choices=["automatic", "assisted"], default="automatic",
                    help="decision policy as in the backend's ai_validation mode")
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
        if f.suffix.lower() in VID_EXTS:
            r = predict_video(ts, f, out, max(1, a.every), not a.hide_rejected)
        else:
            r = predict_image(ts, f, out, not a.hide_rejected)
        print(f"{f.name}: {r['summary']}")
    print(f"outputs in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
