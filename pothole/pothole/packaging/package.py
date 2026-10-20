"""Stage package - package models + model cards (format shared with the backend) + tar.gz bundle."""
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

from ..classification.train_classifier import best_weights as classifier_weights
from ..common import now_iso, path, read_json, write_json_atomic
from ..common.notify import Notifier, kv_table
from ..detection.train_detector import best_weights as detector_weights

LOG = logging.getLogger("pothole.package")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def next_version(models_dir: Path, requested: str = "auto") -> str:
    if requested and requested != "auto":
        return requested if requested.startswith("v") else f"v{requested}"
    nums = [int(m.group(1)) for p in models_dir.glob("pothole_*_v*.pt")
            if (m := re.search(r"_v(\d+)\.pt$", p.name))]
    return f"v{max(nums, default=0) + 1}"


def dataset_entries(cfg: dict) -> list[dict]:
    ds = path(cfg, "dataset_dir")
    counts: Counter = Counter()
    try:
        with open(ds / "manifest.csv", newline="") as f:
            for m in csv.DictReader(f):
                counts[m["source"]] += 1
    except FileNotFoundError:
        pass
    out = []
    for name, s in cfg.get("sources", {}).items():
        if not s.get("enabled", True):
            continue
        src = s.get("url") or (f"kaggle:{s['dataset']}" if s.get("dataset") else s.get("path", ""))
        out.append({"name": s.get("name", name), "source": src, "license_note": s.get("license_note", ""),
                    "images": int(counts.get(name, 0))})
    return out


def ultralytics_version() -> str:
    try:
        import ultralytics

        return f"ultralytics {ultralytics.__version__}"
    except ImportError:  # pragma: no cover
        return "ultralytics"


def make_card(kind: str, version: str, weights: Path, cfg: dict, metrics: dict, thresholds: dict) -> dict:
    det = kind == "detector"
    return {
        "model_type": kind,
        "name": "pothole_det" if det else "pothole_cls",
        "version": version,
        "created_at": now_iso(),
        "framework": ultralytics_version(),
        "base": cfg["detector"]["base"] if det else cfg["classifier"]["base"],
        "classes": ["pothole"] if det else ["not_pothole", "pothole"],
        "imgsz": int(cfg["detector"]["imgsz"] if det else cfg["classifier"]["imgsz"]),
        "datasets": dataset_entries(cfg),
        "metrics": metrics,
        "thresholds": {"auto_accept": float(thresholds["auto_accept"]), "auto_reject": float(thresholds["auto_reject"]),
                       "target_precision": float(cfg["calibrate"]["target_precision"])},
        "sha256": sha256(weights),
        **({} if det else {"crop_pad_ratio": float(cfg["crops"]["pad_ratio"])}),
    }


INSTALL_NAMES = {"detector": "model_pothole", "classifier": "model_pothole_classifier"}

INSTALL_MD = """# Install pothole models {version} into the VIASafe API

The backend loads `/models/model_pothole.pt` (detector) and `/models/model_pothole_classifier.pt`
(crop classifier); each card is read from `X.json` next to `X.pt` and its `sha256` is checked against the file.

```bash
# on the API host, from the road-risk-analysis/ checkout
cp api/models/model_pothole.pt            api/models/model_pothole.pt.bak 2>/dev/null || true
cp api/models/model_pothole_classifier.pt api/models/model_pothole_classifier.pt.bak 2>/dev/null || true
cp install/model_pothole.pt install/model_pothole.json \
   install/model_pothole_classifier.pt install/model_pothole_classifier.json  api/models/
cd api && docker compose restart api worker      # or the service names used in your compose file
```

Check: the API model endpoint / worker log should show `pothole_det:{version}` and `pothole_cls:{version}`
with sha256 matching the card.

Thresholds (TEST split, target precision {target}):
- detector card  : auto_accept={da} auto_reject={dr}  (detector confidence)
- classifier card: auto_accept={ca} auto_reject={cr}  (P(pothole) of the crop, crop_pad_ratio={pad})

sha256:
{shas}
"""


def run(cfg: dict, notifier: Notifier | None) -> dict:
    runs = path(cfg, "runs_dir")
    models = path(cfg, "models_dir")
    models.mkdir(parents=True, exist_ok=True)
    ev = read_json(runs / "eval" / "evaluation.json")
    if not ev:
        raise FileNotFoundError("runs/eval/evaluation.json missing - run evaluate_calibrate first")
    det_w, cls_w = detector_weights(cfg), classifier_weights(cfg)
    # idempotent: if these exact weights were already packaged, reuse that version
    marker = read_json(models / ".last_package.json", {}) or {}
    if marker.get("det_sha") == sha256(det_w) and marker.get("cls_sha") == sha256(cls_w) \
            and (models / f"pothole_det_{marker['version']}.pt").exists():
        LOG.info("already packaged as %s", marker["version"])
        return marker
    version = next_version(models, str(cfg.get("package", {}).get("version", "auto")))
    cal, comb = ev["calibration"], ev["calibration"]["combined"]
    common = {"test_images": ev["test_images"], "calibration_split": "test", "decision_rule": cal["decision_rule"],
              "combined": comb, "combined_assisted": cal.get("combined_assisted", {})}
    det_metrics = {**ev["detector"], "detector_only_accept": cal["det"]["accept_info"], **common}
    cls_metrics = {**{f"crop_{k}": v for k, v in ev["classifier"].items()}, **common,
                   "two_stage_grid": ev.get("two_stage_grid", [])}
    out = {}
    for kind, w, metrics, thr in (("detector", det_w, det_metrics, cal["det"]),
                                  ("classifier", cls_w, cls_metrics, cal["cls"])):
        stem = f"pothole_{'det' if kind == 'detector' else 'cls'}_{version}"
        dst = models / f"{stem}.pt"
        shutil.copy2(w, dst.with_suffix(".pt.tmp"))
        os.replace(dst.with_suffix(".pt.tmp"), dst)
        card = make_card(kind, version, dst, cfg, metrics, thr)
        write_json_atomic(models / f"{stem}.json", card)
        out[kind] = {"weights": str(dst), "card": str(models / f"{stem}.json")}
    # install/ folder: files renamed as the API expects them (+ INSTALL.md)
    inst = models / "install" / version
    shutil.rmtree(inst, ignore_errors=True)
    inst.mkdir(parents=True)
    shas = []
    for kind, names in INSTALL_NAMES.items():
        stem = Path(out[kind]["weights"]).stem
        shutil.copy2(models / f"{stem}.pt", inst / f"{names}.pt")
        shutil.copy2(models / f"{stem}.json", inst / f"{names}.json")
        shas.append(f"  {names}.pt  {sha256(inst / f'{names}.pt')}")
    (inst / "INSTALL.md").write_text(INSTALL_MD.format(
        version=version, target=cfg["calibrate"]["target_precision"], da=cal["det"]["auto_accept"],
        dr=cal["det"]["auto_reject"], ca=cal["cls"]["auto_accept"], cr=cal["cls"]["auto_reject"],
        pad=cfg["crops"]["pad_ratio"], shas="\n".join(shas)))
    out["install_dir"] = str(inst)
    # optional severity model
    sev = runs / "severity" / "train" / "weights" / "best.pt"
    if cfg.get("severity", {}).get("enabled") and sev.exists():
        shutil.copy2(sev, models / f"pothole_sev_{version}.pt")
        out["severity"] = {"weights": str(models / f"pothole_sev_{version}.pt")}
    # bundle
    bundle = models / f"pothole_models_{version}.tar.gz"
    with tarfile.open(bundle, "w:gz") as tar:
        for f in sorted(models.glob(f"pothole_*_{version}.*")):
            if f != bundle and not f.name.endswith(".tar.gz"):
                tar.add(f, arcname=f"pothole_models_{version}/{f.name}")
        for extra in (path(cfg, "dataset_dir") / "report.md", runs / "eval" / "evaluation.json"):
            if extra.exists():
                tar.add(extra, arcname=f"pothole_models_{version}/{extra.name}")
        tar.add(inst, arcname=f"pothole_models_{version}/install")
    info = {"version": version, "files": out, "bundle": str(bundle), "det_sha": sha256(det_w),
            "cls_sha": sha256(cls_w), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json_atomic(models / ".last_package.json", info)

    host_models = os.environ.get("HOST_MODELS_DIR", str(models))
    host = os.environ.get("HOST_SSH", "<user>@<server>")
    scp = f"scp {host}:{host_models}/pothole_models_{version}.tar.gz ."
    scp2 = f"scp '{host}:{host_models}/pothole_*_{version}.*' ."
    LOG.info("packaged %s -> %s\n  %s", version, bundle, scp)
    if notifier:
        rows = {"version": version,
                **{f"det {k}": v for k, v in ev["detector"].items()},
                **{f"cls {k}": v for k, v in ev["classifier"].items()},
                "det thresholds": f"accept {cal['det']['auto_accept']} / reject {cal['det']['auto_reject']}",
                "cls thresholds": f"accept {cal['cls']['auto_accept']} / reject {cal['cls']['auto_reject']}",
                "auto-accept precision (test)": comb["auto_accept_precision"],
                "recall loss (test)": comb["recall_loss"],
                "review share": comb["share_review"],
                "models dir (host)": host_models, "bundle": Path(bundle).name,
                "copy bundle": scp, "copy files": scp2,
                "install": f"tar xzf {Path(bundle).name}; see pothole_models_{version}/install/INSTALL.md "
                           "(model_pothole.* + model_pothole_classifier.* -> api/models/, restart api + worker)"}
        t, h = kv_table(rows, f"Pothole models {version} ready")
        notifier.send(f"models {version} ready", t, h)
    return info
