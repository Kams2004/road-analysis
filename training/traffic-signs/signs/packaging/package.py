"""Stage 7 - package both models + model cards (same format as the pothole cards, plus per-class thresholds and
taxonomy_version) + install/vN/ (model_signs.*, model_signs_classifier.*, INSTALL.md, taxonomy.yaml) + tar.gz."""
from __future__ import annotations

import csv
import hashlib
import logging
import os
import re
import shutil
import tarfile
import time
from collections import Counter
from pathlib import Path

from ..common import now_iso, path, read_json, write_json_atomic
from ..common.notify import Notifier, kv_table
from ..data.taxonomy import load_taxonomy

LOG = logging.getLogger("signs.package")
DEFAULT_HOST_SSH = "ulrich@185.182.184.188"
INSTALL_NAMES = {"detector": "model_signs", "classifier": "model_signs_classifier"}
DET_SOURCES = ("openimages", "own_frames")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def next_version(models_dir: Path, requested: str = "auto") -> str:
    if requested and requested != "auto":
        return requested if requested.startswith("v") else f"v{requested}"
    nums = [int(m.group(1)) for p in models_dir.glob("signs_*_v*.pt") if (m := re.search(r"_v(\d+)\.pt$", p.name))]
    return f"v{max(nums, default=0) + 1}"


def dataset_entries(cfg: dict, kind: str) -> list[dict]:
    """Datasets used by each model, with licence notes and image / crop counts."""
    det_counts: Counter = Counter()
    try:
        with open(path(cfg, "dataset_dir") / "manifest.csv", newline="") as f:
            for m in csv.DictReader(f):
                det_counts[m["source"]] += 1
    except FileNotFoundError:
        pass
    crop_counts: Counter = Counter()
    try:
        with open(path(cfg, "crops_dir") / "crops.csv", newline="") as f:
            for r in csv.DictReader(f):
                crop_counts[r.get("source", "")] += 1
    except FileNotFoundError:
        pass
    out = []
    for name, s in cfg.get("sources", {}).items():
        if not s.get("enabled", True):
            continue
        if kind == "detector" and s.get("type") not in DET_SOURCES:
            continue
        if s.get("type") == "openimages":
            src = s.get("image_url", "").split("{")[0] + " (+ official bbox CSVs)"
        elif s.get("files"):
            src = ", ".join(v["url"] for v in s["files"].values())
        else:
            src = s.get("local_crops_dir") or s.get("own_dir") or s.get("templates_dir") or ""
        e = {"name": s.get("name", name), "source": src, "license_note": s.get("license_note", "")}
        if kind == "detector":
            e["images"] = int(det_counts.get(name, 0))
        else:
            e["crops"] = int(crop_counts.get(name, 0))
        out.append(e)
    return out


def ultralytics_version() -> str:
    try:
        import ultralytics

        return f"ultralytics {ultralytics.__version__}"
    except ImportError:  # pragma: no cover
        return "ultralytics"


def make_card(kind: str, version: str, weights: Path, cfg: dict, metrics: dict, thresholds: dict,
              classes: list[str], tax) -> dict:
    det = kind == "detector"
    thr = {"auto_accept": float(thresholds["auto_accept"]), "auto_reject": float(thresholds["auto_reject"]),
           "target_precision": float(cfg["calibrate"]["target_precision"]),
           "per_class": {c: {k: v for k, v in d.items() if k in ("auto_accept", "auto_reject", "support",
                                                                  "precision", "test_predictions")}
                         for c, d in thresholds.get("per_class", {}).items()}}
    if not det:
        thr.update({"reject_class": thresholds.get("reject_class", tax.reject),
                    "reject_class_threshold": float(thresholds.get("reject_class_threshold", 1.0)),
                    "unknown_class": thresholds.get("unknown_class", tax.unknown),
                    "fallback_rule": thresholds.get("fallback_rule", "")})
    card = {
        "model_type": kind,
        "name": "signs_det" if det else "signs_cls",
        "version": version,
        "created_at": now_iso(),
        "framework": ultralytics_version(),
        "base": cfg["detector"]["base"] if det else cfg["classifier"]["base"],
        "classes": classes,
        "imgsz": int(cfg["detector"]["imgsz"] if det else cfg["classifier"]["imgsz"]),
        "datasets": dataset_entries(cfg, kind),
        "metrics": metrics,
        "thresholds": thr,
        "sha256": sha256(weights),
    }
    if not det:
        card["crop_pad_ratio"] = float(cfg["crops"]["pad_ratio"])
        card["labels"] = tax.labels(classes)
    card["taxonomy_version"] = tax.version
    card["taxonomy_sha256"] = tax.sha256()
    return card


INSTALL_MD = """# Install traffic-sign models {version} into the VIASafe API

Two-stage: `model_signs.pt` (detector: {det_classes}) and `model_signs_classifier.pt` (crop classifier,
{n_cls} classes = taxonomy codes, taxonomy {tax_version}). Each card is `X.json` next to `X.pt`; check the
card `sha256` against the file before loading.

```bash
# on the API host, from the road-risk-analysis/ checkout
cp ai/models/model_signs.pt            ai/models/model_signs.pt.bak 2>/dev/null || true
cp ai/models/model_signs_classifier.pt ai/models/model_signs_classifier.pt.bak 2>/dev/null || true
cp install/model_signs.pt install/model_signs.json \\
   install/model_signs_classifier.pt install/model_signs_classifier.json install/taxonomy.yaml ai/models/
cd api && docker compose restart api worker      # or the service names used in your compose file
```

Crop rule (must be identical in the API): padding = round({pad} x box width) left/right and
round({pad} x box height) top/bottom around the integer detector box, clipped to the image, NOT squared;
the classifier resizes to {cls_imgsz} px itself. NO horizontal flip anywhere (left/right signs).

Decision rule (thresholds in the cards, calibrated on TEST, target precision {target}):
{rule}

Detector thresholds (per class): {det_thr}
Classifier: global auto_accept={ca}, unknown fallback (auto_reject)={cr}, not_a_sign reject threshold={rt};
per-class auto_accept in model_signs_classifier.json -> thresholds.per_class (1.0 = always review).

sha256:
{shas}
"""


def run(cfg: dict, notifier: Notifier | None) -> dict:
    tax = load_taxonomy(cfg)
    runs, models = path(cfg, "runs_dir"), path(cfg, "models_dir")
    models.mkdir(parents=True, exist_ok=True)
    ev = read_json(runs / "eval" / "evaluation.json")
    if not ev:
        raise FileNotFoundError("runs/eval/evaluation.json missing - run evaluate_calibrate first")
    det_w = runs / "detector" / "train" / "weights" / "best.pt"
    cls_w = runs / "classifier" / "train" / "weights" / "best.pt"
    marker = read_json(models / ".last_package.json", {}) or {}
    if marker.get("det_sha") == sha256(det_w) and marker.get("cls_sha") == sha256(cls_w) \
            and (models / f"signs_det_{marker['version']}.pt").exists():
        LOG.info("already packaged as %s", marker["version"])
        return marker
    version = next_version(models, str(cfg.get("package", {}).get("version", "auto")))
    thr = ev["thresholds"]
    common = {"test_images": ev["test_images"], "calibration_split": "test", "decision_rule": ev["decision_rule"],
              "two_stage": ev["two_stage"], "false_positives_by_category": ev["false_positives_by_category"],
              "own_videos": ev.get("own_videos", {})}
    det_metrics = {**ev["detector"], "detector_only": ev.get("detector_only", {}), **common}
    cls_metrics = {**{f"crop_{k}": v for k, v in ev["classifier"].items()},
                   "not_a_sign_test_confusions": ev.get("not_a_sign_test_confusions", {}), **common}
    classes = {"detector": tax.detector_classes, "classifier": ev["classifier_names"]}
    out: dict = {}
    for kind, w, metrics, t in (("detector", det_w, det_metrics, thr["detector"]),
                                ("classifier", cls_w, cls_metrics, thr["classifier"])):
        stem = f"signs_{'det' if kind == 'detector' else 'cls'}_{version}"
        dst = models / f"{stem}.pt"
        shutil.copy2(w, dst.with_suffix(".pt.tmp"))
        os.replace(dst.with_suffix(".pt.tmp"), dst)
        write_json_atomic(models / f"{stem}.json", make_card(kind, version, dst, cfg, metrics, t, classes[kind], tax))
        out[kind] = {"weights": str(dst), "card": str(models / f"{stem}.json")}
    inst = models / "install" / version
    shutil.rmtree(inst, ignore_errors=True)
    inst.mkdir(parents=True)
    shas = []
    for kind, n in INSTALL_NAMES.items():
        stem = Path(out[kind]["weights"]).stem
        shutil.copy2(models / f"{stem}.pt", inst / f"{n}.pt")
        shutil.copy2(models / f"{stem}.json", inst / f"{n}.json")
        shas.append(f"  {n}.pt  {sha256(inst / f'{n}.pt')}")
    shutil.copy2(tax.source, inst / "taxonomy.yaml")
    ct = thr["classifier"]
    (inst / "INSTALL.md").write_text(INSTALL_MD.format(
        version=version, det_classes=", ".join(tax.detector_classes), n_cls=len(classes["classifier"]),
        tax_version=tax.version, pad=cfg["crops"]["pad_ratio"], cls_imgsz=cfg["classifier"]["imgsz"],
        target=cfg["calibrate"]["target_precision"], rule=ev["decision_rule"],
        det_thr="; ".join(f"{k}: accept {v['auto_accept']} reject {v['auto_reject']}"
                          for k, v in thr["detector"]["per_class"].items()),
        ca=ct["auto_accept"], cr=ct["auto_reject"], rt=ct.get("reject_class_threshold"), shas="\n".join(shas)))
    out["install_dir"] = str(inst)
    bundle = models / f"signs_models_{version}.tar.gz"
    with tarfile.open(bundle, "w:gz") as tar:
        for f in sorted(models.glob(f"signs_*_{version}.*")):
            if not f.name.endswith(".tar.gz"):
                tar.add(f, arcname=f"signs_models_{version}/{f.name}")
        for extra in (path(cfg, "dataset_dir") / "report.md", path(cfg, "crops_dir") / "crops_report.json",
                      runs / "eval" / "evaluation.json", runs / "eval" / "classifier_confusion_matrix.png",
                      runs / "eval" / "classifier_confusion_matrix.csv"):
            if extra.exists():
                tar.add(extra, arcname=f"signs_models_{version}/{extra.name}")
        tar.add(inst, arcname=f"signs_models_{version}/install")
    info = {"version": version, "files": out, "bundle": str(bundle), "det_sha": sha256(det_w),
            "cls_sha": sha256(cls_w), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json_atomic(models / ".last_package.json", info)

    host_models = os.environ.get("HOST_MODELS_DIR") or str(models)
    host = os.environ.get("HOST_SSH") or DEFAULT_HOST_SSH
    scp = f"scp {host}:{host_models}/signs_models_{version}.tar.gz ."
    LOG.info("packaged %s -> %s\n  %s", version, bundle, scp)
    if notifier:
        d, c, ts = ev["detector"], ev["classifier"], ev["two_stage"]["automatic"]
        fps = ev["false_positives_by_category"]
        rows = {"version": version,
                "detector mAP50 / mAP50-95": f"{d['mAP50']} / {d['mAP50_95']}",
                **{f"detector {k} mAP50": v.get("mAP50") for k, v in d["per_class"].items()},
                "classifier top1 / top5": f"{c.get('top1_acc')} / {c.get('top5_acc')}",
                "classifier classes": len(classes["classifier"]),
                "auto-accept precision (test, automatic)": ts["auto_accept_precision"],
                "auto-accept precision (test, assisted)": ev["two_stage"]["assisted"]["auto_accept_precision"],
                "recall loss": ts["recall_loss"], "review share": ts["share_review"],
                "false positives detector -> after classifier": ", ".join(
                    f"{k} {v['detector_fp']}->{v['after_classifier']}" for k, v in list(fps.items())[:10]) or "-",
                "models dir (host)": host_models, "bundle": bundle.name, "copy bundle": scp,
                "install": f"tar xzf {bundle.name}; see signs_models_{version}/install/INSTALL.md "
                           "(model_signs.* + model_signs_classifier.* + taxonomy.yaml -> ai/models/)"}
        t, h = kv_table(rows, f"Traffic-sign models {version} ready")
        notifier.send(f"models {version} ready", t, h)
    return info
