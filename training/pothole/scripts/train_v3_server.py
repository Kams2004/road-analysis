"""
Pothole detector v3 (0 pothole, 1 degraded_road) trained on the SERVER (CPU) with e-mail follow-up.

Runs inside the kit's container (./run.sh v3), so it keeps the kit's guarantees: own container, CPU / RAM caps,
lowest CPU and IO priority, nothing else touched. Resumable: started again after a stop or a crash, it goes on
from the last finished epoch (work/v3/train/weights/last.pt).

E-mails (pothole/.env: SMTP_USER, SMTP_PASSWORD, NOTIFY_TO): start, first epoch (with the estimated end), every
`--notify-every` epochs, every new best model, stop / failure (with the error), and the end - with the comparison
against the production detector on the same TEST split.

    ./run.sh v3            # detached; ./run.sh logs | stop
    ./run.sh v3-smoke      # 1 short epoch on 2 % of the data + one e-mail: checks the whole chain in minutes
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/app")

from pothole.common.notify import Notifier, kv_table  # noqa: E402

TITLE = "Pothole detector v3"        # name used in the e-mails (--title)

os.environ.setdefault("TZ", "Africa/Douala")          # times of the e-mails = Cameroon time
time.tzset()

KEYS = {"precision": "metrics/precision(B)", "recall": "metrics/recall(B)",
        "mAP50": "metrics/mAP50(B)", "mAP50_95": "metrics/mAP50-95(B)"}


def _hm(seconds: float) -> str:
    m = int(seconds // 60)
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{m} min"


def _host() -> dict:
    mem = {l.split(":")[0]: int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines() if ":" in l}
    return {"host CPUs": os.cpu_count(), "load (1/5/15 min)": Path("/proc/loadavg").read_text().split()[:3],
            "RAM available": f"{mem.get('MemAvailable', 0) / 1048576:.1f} GB"}


class Follow:
    """E-mails of one run (never raises: a failed mail is logged and the training goes on)."""

    def __init__(self, out: Path, tag: str, every: int):
        self.n = Notifier(log_path=out / "notifications.log")
        self.tag, self.every = tag, max(1, every)
        self.t0 = time.time()
        self.epoch_t = time.time()
        self.durations: list[float] = []
        self.best = -1.0
        self.best_epoch = 0
        self.seen = 0
        self.last_rows: dict = {}

    def mail(self, subject: str, rows: dict, title: str = "", extra: str = "") -> None:
        text, html = kv_table(rows, title)
        if extra:
            text += "\n\n" + extra
            html += "<pre>" + extra.replace("&", "&amp;").replace("<", "&lt;") + "</pre>"
        try:
            self.n.send(f"{self.tag}: {subject}", text, html)
        except Exception as exc:                       # belt and braces: Notifier.send does not raise
            print(f"notification failed: {exc}", flush=True)

    def on_epoch(self, trainer) -> None:
        now = time.time()
        epoch, total = trainer.epoch + 1, trainer.epochs
        if epoch <= self.seen or epoch > total:        # also called after the final validation
            return
        self.seen = epoch
        self.durations.append(now - self.epoch_t)
        self.epoch_t = now
        m = {k: round(float(trainer.metrics.get(v, 0.0)), 4) for k, v in KEYS.items()}
        fitness = float(getattr(trainer, "fitness", None) or 0.0)
        is_best = fitness > self.best + 1e-6
        if is_best:
            self.best, self.best_epoch = fitness, epoch
        recent = self.durations[-5:]
        per_epoch = sum(recent) / len(recent)
        left = (total - epoch) * per_epoch
        rows = {"epoch": f"{epoch} / {total}", **m,
                "best so far": f"epoch {self.best_epoch} (mAP50-95 {self.best:.4f})" if self.best_epoch else "-",
                "time per epoch": _hm(per_epoch), "time left (at most)": _hm(left),
                "ends around (at the latest)": time.strftime("%a %d %b %H:%M", time.localtime(now + left)),
                "stops earlier when": f"no better model for {trainer.args.patience} epochs"}
        self.last_rows = rows
        print("EPOCH", json.dumps(rows), flush=True)
        if epoch == 1 or epoch % self.every == 0 or epoch == total or (is_best and epoch > 3):
            what = "first epoch done" if epoch == 1 else ("new best model" if is_best else "progress")
            self.mail(f"epoch {epoch}/{total} - {what} - mAP50 {m['mAP50']:.3f}", {**rows, **_host()},
                      f"{TITLE} - training on the server")


def _data_yaml(src: Path, out: Path) -> Path:
    """Copy of the dataset's data.yaml with `path` = where the dataset lies in this container."""
    import yaml
    d = yaml.safe_load(src.read_text())
    d["path"] = str(src.parent.resolve())
    dst = out / "data.yaml"
    dst.write_text(yaml.safe_dump(d, sort_keys=False))
    return dst


def _count(root: Path, split: str) -> str:
    img = root / split / "images"
    lab = root / split / "labels"
    n = sum(1 for _ in img.iterdir()) if img.is_dir() else 0
    pos = sum(1 for f in lab.glob("*.txt") if f.stat().st_size > 0) if lab.is_dir() else 0
    return f"{n} images, {pos} with boxes"


def main() -> int:
    global TITLE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/work/data/v3/data.yaml")
    ap.add_argument("--base", default="/work/base/model_pothole.pt", help="production detector (start + comparison)")
    ap.add_argument("--out", default="/work/v3")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr0", type=float, default=0.003)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--notify-every", type=int, default=5)
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the train split (smoke test)")
    ap.add_argument("--no-compare", action="store_true")
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--title", default=TITLE, help="name used in the e-mails")
    a = ap.parse_args()
    TITLE = a.title

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    follow = Follow(out, a.tag, a.notify_every)
    src = Path(a.data)
    last = out / "train" / "weights" / "last.pt"
    best = out / "train" / "weights" / "best.pt"
    resumed = last.exists()

    def stopped(signum, _frame):
        follow.mail("stopped - can be resumed", {**follow.last_rows, "signal": signum,
                    "resume with": "./run.sh v3   (goes on from the last finished epoch)"}, "Training stopped")
        sys.exit(143)
    signal.signal(signal.SIGTERM, stopped)

    try:
        import torch
        from ultralytics import YOLO
        threads = int(os.environ.get("OMP_NUM_THREADS") or 6)
        torch.set_num_threads(threads)
        data = _data_yaml(src, out)
        follow.mail("resumed" if resumed else "started", {
            "dataset": str(src.parent), "train": _count(src.parent, "train"), "val": _count(src.parent, "val"),
            "test": _count(src.parent, "test"), "classes": "pothole, degraded_road",
            "start model": a.base if not resumed else f"{last} (resume)", "epochs (at most)": a.epochs,
            "early stop": f"no better model for {a.patience} epochs", "image size": a.imgsz, "batch": a.batch,
            "CPU threads": threads, **_host(),
            "next e-mails": f"after the first epoch (with the estimated end), then every {a.notify_every} epochs, "
                            "at every new best model, and at the end"},
            f"{TITLE} - training on the server")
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
                optimizer="SGD", lr0=a.lr0, lrf=0.1, warmup_epochs=2, cos_lr=True,
                # dashcam framing: no vertical flips, mild colour changes, zoom for close potholes
                scale=0.6, translate=0.1, fliplr=0.5, flipud=0.0, mosaic=1.0, close_mosaic=10, mixup=0.0,
                hsv_h=0.01, hsv_s=0.5, hsv_v=0.35, seed=42, deterministic=False, plots=True, verbose=True,
                amp=False)
        rows: dict = {"epochs run": len(follow.durations), "best epoch": follow.best_epoch or "-",
                      "training time (this run)": _hm(time.time() - follow.t0), "best model": str(best)}
        extra = ""
        if not a.no_compare and best.exists():
            import train_v2
            ns = argparse.Namespace(out=str(out), data=str(data), new=str(best), old=a.base, imgsz=a.imgsz,
                                    batch=a.batch, device="cpu")
            train_v2.compare(ns)
            res = json.loads((out / "compare.json").read_text())
            new, old, full = res["new_pothole_only"], res["old_pothole_only"], res["new_on_test"]
            for k in ("precision", "recall", "mAP50", "mAP50_95"):
                rows[f"potholes {k}: start model -> {a.tag}"] = f"{old[k]:.3f} -> {new[k]:.3f}"
            for cls, v in full.get("per_class", {}).items():
                rows[f"{a.tag} on TEST, {cls}"] = (f"precision {v['precision']:.3f}, recall {v['recall']:.3f}, "
                                              f"mAP50 {v['mAP50']:.3f}")
            extra = ("Figures on the TEST split (frames the model never saw). 'start model -> new' compares both\n"
                     "detectors on the pothole boxes only; the production detector has no degraded_road class.\n"
                     f"Details: {out}/compare.json   Curves: {out}/train/results.png")
        (out / "DONE").write_text(json.dumps(rows, indent=1))
        follow.mail("FINISHED", rows, f"{TITLE} - training finished", extra)
        return 0
    except SystemExit:
        raise
    except BaseException as exc:
        tb = traceback.format_exc()
        print(tb, flush=True)
        follow.mail(f"FAILED - {type(exc).__name__}", {**follow.last_rows, "error": str(exc)[:300],
                    "resume with": "./run.sh v3   (goes on from the last finished epoch)"},
                    "Training failed", tb[-3000:])
        return 1


if __name__ == "__main__":
    sys.exit(main())
