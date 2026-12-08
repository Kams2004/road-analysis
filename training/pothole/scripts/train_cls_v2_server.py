"""
Pothole crop classifier v2 (pothole / degraded_road / not_pothole) trained on the SERVER (CPU), e-mail follow-up.

Data: scripts/build_cls_v2.py (/work/cls_v2/data: square crops of Cameroon dashcam frames, crops.csv). Runs in the
kit's container (./run.sh cls2): own container, CPU / RAM caps, lowest priority. Resumable (run/train/weights/last.pt).

E-mails (pothole/.env): start, first epoch (with the estimated end), every `--notify-every` epochs, every new best
model, stop / failure, and the end - with the comparison against the classifier in production on the SAME boxes:
what detector v3 raises on frames it never trained on, and the validators' decisions kept out of the training -
those on videos no model has seen apart from those on videos the detector trained on (crops.csv `known_video`).

    ./run.sh cls2             # detached; ./run.sh logs | stop
    ./run.sh cls2-smoke       # 1 short epoch on 5 % of the data + one e-mail: checks the whole chain in minutes
    ./run.sh cls2-eval        # no training: scores the production classifier on the test boxes (baseline)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/app")

from train_v3_server import Follow as _Follow, _hm, _host  # noqa: E402  (e-mails, Cameroon time)

POSITIVE = ("pothole", "degraded_road")
CROP = {"crop_square": True, "crop_pad_ratio": 0.25, "crop_min_side_px": 48}     # = build_cls_v2.py defaults
# (the card takes the crop actually used from the dataset's report.json)
OLD_PAD = 0.15                                                                    # classifier v1: plain padded crop
SIZE_REASONS = ("trop_petit",)       # a real hole rejected for its size: the width rule's job, scored apart


class Follow(_Follow):
    def on_epoch(self, trainer) -> None:
        now = time.time()
        epoch, total = trainer.epoch + 1, trainer.epochs
        if epoch <= self.seen or epoch > total:
            return
        self.seen = epoch
        self.durations.append(now - self.epoch_t)
        self.epoch_t = now
        acc = round(float((trainer.metrics or {}).get("metrics/accuracy_top1", 0.0)), 4)
        fitness = float(getattr(trainer, "fitness", None) or 0.0)
        is_best = fitness > self.best + 1e-6
        if is_best:
            self.best, self.best_epoch, self.best_acc = fitness, epoch, acc
        recent = self.durations[-5:]
        per_epoch = sum(recent) / len(recent)
        left = (total - epoch) * per_epoch
        rows = {"epoch": f"{epoch} / {total}", "accuracy on the validation crops": acc,
                "best so far": f"epoch {self.best_epoch} (accuracy {getattr(self, 'best_acc', 0):.4f})" if self.best_epoch else "-",
                "time per epoch": _hm(per_epoch), "time left (at most)": _hm(left),
                "ends around (at the latest)": time.strftime("%a %d %b %H:%M", time.localtime(now + left)),
                "stops earlier when": f"no better model for {trainer.args.patience} epochs"}
        self.last_rows = rows
        print("EPOCH", json.dumps(rows), flush=True)
        if epoch == 1 or epoch % self.every == 0 or epoch == total or (is_best and epoch > 3):
            what = "first epoch done" if epoch == 1 else ("new best model" if is_best else "progress")
            self.mail(f"epoch {epoch}/{total} - {what} - accuracy {acc:.3f}", {**rows, **_host()},
                      "Pothole classifier v2 - training on the server")


# ── scoring: P(pothole or degraded road) of test boxes, for any classifier ──────────────────────────────────────

def _old_crop_box(x1, y1, x2, y2, W, H, pad):
    px, py = int(round(pad * (x2 - x1))), int(round(pad * (y2 - y1)))
    return max(0, x1 - px), max(0, y1 - py), min(W, x2 + px), min(H, y2 + py)


def score(weights: str, rows: list[dict], data: Path, roots: dict, square: bool, imgsz: int = 224, batch: int = 64) -> list[float]:
    """P(positive) of each row. square=True: the dataset's crop files; False: classifier v1's plain padded crop,
    cut again from the frame."""
    from PIL import Image
    from ultralytics import YOLO
    model = YOLO(weights)
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    pos = [i for i, n in names.items() if n in POSITIVE]
    out: list[float] = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        if square:
            imgs = [str(data / r["file"]) for r in chunk]
        else:
            imgs = []
            for r in chunk:
                with Image.open(roots[r["root"]] / r["frame"]) as im:
                    im = im.convert("RGB")
                    box = _old_crop_box(int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"]), im.width, im.height, OLD_PAD)
                    imgs.append(im.crop(box))
        for res in model.predict(imgs, imgsz=imgsz, device="cpu", verbose=False):
            out.append(min(1.0, float(sum(res.probs.data[j] for j in pos))))
    return out


def curve(pos: list[float], neg: list[float]) -> dict:
    """What a reject threshold does: share of the real ones kept vs share of the false ones removed."""
    if not pos or not neg:
        return {"real": len(pos), "false": len(neg)}
    out: dict = {"real": len(pos), "false": len(neg)}
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    out["auc"] = round(wins / (len(pos) * len(neg)), 4)
    sp = sorted(pos)
    for keep in (0.99, 0.97, 0.95, 0.90):
        k = int((1.0 - keep) * len(sp))                 # real ones that may fall at or under the threshold
        t = sp[k - 1] if k > 0 else min(0.0, sp[0] - 1e-9)
        out[f"keep{int(keep * 100)}"] = {"threshold": round(max(0.0, t), 4),
                                         "real_kept": round(sum(p > t for p in pos) / len(pos), 4),
                                         "false_removed": round(sum(n <= t for n in neg) / len(neg), 4)}
    out["at_0.5"] = {"real_kept": round(sum(p > 0.5 for p in pos) / len(pos), 4),
                     "false_removed": round(sum(n <= 0.5 for n in neg) / len(neg), 4)}
    return out


def evaluate(weights: str, data: Path, roots: dict, square: bool, imgsz: int = 224) -> dict:
    rows = [r for r in csv.DictReader(open(data / "crops.csv")) if r["split"] == "test"]
    p = score(weights, rows, data, roots, square, imgsz)
    for r, v in zip(rows, p):
        r["p"] = v
    is_pos = lambda r: r["cls"] in POSITIVE                                   # noqa: E731
    conf = lambda r: float(r["conf"] or 0)                                    # noqa: E731
    known = lambda r: r.get("known_video", "1") != "0"                        # noqa: E731  (video in dataset v3)
    small = [r for r in rows if r["source"] == "review" and r["reason"] in SIZE_REASONS]
    rows = [r for r in rows if not (r["source"] == "review" and r["reason"] in SIZE_REASONS)]
    sets = {
        "detector v3 boxes on test frames, confidence >= 0.25":
            [r for r in rows if r["source"] in ("v3_match", "v3_false") and conf(r) >= 0.25],
        "detector v3 boxes on test frames, confidence 0.10 - 0.25":
            [r for r in rows if r["source"] in ("v3_match", "v3_false") and conf(r) < 0.25],
        "validators' decisions kept out of training, videos no model has seen":
            [r for r in rows if r["source"] == "review" and not known(r)],
        "validators' decisions kept out of training, videos the detector trained on":
            [r for r in rows if r["source"] == "review" and known(r)],
        "annotated boxes vs boxes rejected in production":
            [r for r in rows if r["source"] in ("gt", "prod_rejected")],
    }
    res = {name: curve([r["p"] for r in rs if is_pos(r)], [r["p"] for r in rs if not is_pos(r)])
           for name, rs in sets.items()}
    new_reviews = sets["validators' decisions kept out of training, videos no model has seen"]
    if small and any(is_pos(r) for r in new_reviews):
        # real holes rejected as too small, against the accepted ones of the same videos (not a filter target)
        res["rejected as too small (width rule), against the accepted ones of the new videos"] = curve(
            [r["p"] for r in new_reviews if is_pos(r)], [r["p"] for r in small if not known(r)] or [r["p"] for r in small])
    by_reason: dict = {}
    for r in new_reviews:
        if not is_pos(r):
            by_reason.setdefault(r["reason"] or "-", []).append(r["p"])
    res["_by_reason_new_videos"] = {k: {"n": len(v), "mean_p": round(sum(v) / len(v), 3),
                                        "under_0.5": sum(x <= 0.5 for x in v)} for k, v in sorted(by_reason.items())}
    return res


def _lines(title: str, res: dict) -> list[str]:
    out = [title]
    for name, c in res.items():
        if name.startswith("_"):
            continue
        if "auc" not in c:
            out.append(f"  {name}: {c['real']} real, {c['false']} false - too few to score")
            continue
        k = c["keep97"]
        out.append(f"  {name} ({c['real']} real, {c['false']} false): keeping {k['real_kept']:.0%} of the real ones removes "
                   f"{k['false_removed']:.0%} of the false ones (reject at {k['threshold']:.2f}); "
                   f"keeping {c['keep90']['real_kept']:.0%} removes {c['keep90']['false_removed']:.0%}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/work/cls_v2/data")
    ap.add_argument("--out", default="/work/cls_v2/run")
    ap.add_argument("--base", default="/work/cls_v2/base/yolov8s-cls.pt", help="start weights (ImageNet)")
    ap.add_argument("--old", default="/work/cls_v2/base/model_pothole_classifier.pt", help="classifier in production")
    ap.add_argument("--frames-v3", default="/work/data/v3")
    ap.add_argument("--frames-review", default="/work/size_exp/frames")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--notify-every", type=int, default=5)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--no-compare", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="score --old on the test boxes and stop (no training, no e-mail)")
    ap.add_argument("--tag", default="classifier v2")
    a = ap.parse_args()

    data, out = Path(a.data), Path(a.out)
    roots = {"v3": Path(a.frames_v3), "review": Path(a.frames_review)}
    if a.eval_only:
        res = evaluate(a.old, data, roots, square=False)
        out.mkdir(parents=True, exist_ok=True)
        (out / "baseline_old.json").write_text(json.dumps(res, indent=1))
        print("\n".join(_lines("Classifier in production (v1) on the test boxes:", res)), flush=True)
        return 0

    out.mkdir(parents=True, exist_ok=True)
    follow = Follow(out, a.tag, a.notify_every)
    last, best = out / "train" / "weights" / "last.pt", out / "train" / "weights" / "best.pt"
    resumed = last.exists()

    def stopped(signum, _frame):
        follow.mail("stopped - can be resumed", {**follow.last_rows, "signal": signum,
                    "resume with": "./run.sh cls2   (goes on from the last finished epoch)"}, "Training stopped")
        sys.exit(143)
    signal.signal(signal.SIGTERM, stopped)

    try:
        import torch
        from ultralytics import YOLO
        threads = int(os.environ.get("OMP_NUM_THREADS") or 6)
        torch.set_num_threads(threads)
        report = json.loads((data / "report.json").read_text())
        count = lambda sp: ", ".join(f"{c} {v.get('FILES', 0)}" for c, v in report["crops"][sp].items())   # noqa: E731
        follow.mail("resumed" if resumed else "started", {
            "classes": ", ".join(report["classes"]), "train crops": count("train"), "validation crops": count("val"),
            "test crops": count("test"), "start model": a.base if not resumed else f"{last} (resume)",
            "epochs (at most)": a.epochs, "early stop": f"no better model for {a.patience} epochs",
            "image size": a.imgsz, "batch": a.batch, "CPU threads": threads, **_host(),
            "next e-mails": f"after the first epoch (with the estimated end), then every {a.notify_every} epochs, "
                            "at every new best model, and at the end"},
            "Pothole classifier v2 - training on the server")
        if resumed:
            model = YOLO(str(last))
            model.add_callback("on_fit_epoch_end", follow.on_epoch)
            model.train(resume=True)
        else:
            model = YOLO(a.base)
            model.add_callback("on_fit_epoch_end", follow.on_epoch)
            model.train(
                data=str(data), epochs=a.epochs, patience=a.patience, imgsz=a.imgsz, batch=a.batch, device="cpu",
                workers=a.workers, project=str(out), name="train", exist_ok=True, fraction=a.fraction,
                cos_lr=True, warmup_epochs=2, seed=42, deterministic=False, plots=True, verbose=True, amp=False,
                # small low-resolution crops: keep most of the crop, gentle colours, no heavy erasing / RandAugment
                scale=0.3, fliplr=0.5, flipud=0.0, erasing=0.1, auto_augment=None, hsv_h=0.01, hsv_s=0.4, hsv_v=0.3,
                dropout=0.1)
        rows: dict = {"epochs run": len(follow.durations), "best epoch": follow.best_epoch or "-",
                      "accuracy on the validation crops": getattr(follow, "best_acc", "-"),
                      "training time (this run)": _hm(time.time() - follow.t0), "best model": str(best)}
        extra = ""
        if not a.no_compare and best.exists():
            new = evaluate(str(best), data, roots, square=True, imgsz=a.imgsz)
            old = evaluate(a.old, data, roots, square=False) if Path(a.old).exists() else {}
            main_set = "detector v3 boxes on test frames, confidence >= 0.25"
            k = new[main_set].get("keep97", {})
            names = YOLO(str(best)).names
            card = {
                "model_type": "classifier", "name": "pothole_cls", "version": "v2",
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "framework": f"ultralytics {__import__('ultralytics').__version__}", "base": Path(a.base).name,
                "classes": [names[i] for i in sorted(names)], "imgsz": a.imgsz,
                **{**CROP, "crop_pad_ratio": report["crop"]["pad_ratio"], "crop_min_side_px": report["crop"]["min_side_px"]},
                "datasets": [{"name": "VIASafe Cameroon dashcam crops (Label Studio boxes, detector v3 boxes, "
                                      "validators' decisions)", "source": "scripts/build_cls_v2.py", "images": None}],
                "metrics": {"val_accuracy": getattr(follow, "best_acc", None), "test": new, "previous_classifier_test": old},
                "thresholds": {"auto_accept": 1.0, "auto_reject": k.get("threshold"), "target_precision": None},
                "sha256": hashlib.sha256(best.read_bytes()).hexdigest(),
            }
            (out / "model_pothole_classifier.json").write_text(json.dumps(card, indent=1))
            (out / "compare.json").write_text(json.dumps({"new": new, "old": old}, indent=1))
            for name, c in new.items():
                if "auc" in c and not name.startswith("_"):
                    o = old.get(name, {})
                    rows[name] = (f"keeping 97 % of the real ones removes {c['keep97']['false_removed']:.0%} of the false ones"
                                  + (f" (production classifier: {o['keep97']['false_removed']:.0%})" if "auc" in o else ""))
            extra = "\n".join(_lines("New classifier:", new) + ([""] + _lines("Classifier in production:", old) if old else [])
                              + ["", f"Details: {out}/compare.json   Card: {out}/model_pothole_classifier.json"])
        (out / "DONE").write_text(json.dumps(rows, indent=1))
        follow.mail("FINISHED", rows, "Pothole classifier v2 - training finished", extra)
        return 0
    except SystemExit:
        raise
    except BaseException as exc:
        tb = traceback.format_exc()
        print(tb, flush=True)
        follow.mail(f"FAILED - {type(exc).__name__}", {**follow.last_rows, "error": str(exc)[:300],
                    "resume with": "./run.sh cls2   (goes on from the last finished epoch)"},
                    "Training failed", tb[-3000:])
        return 1


if __name__ == "__main__":
    sys.exit(main())
