"""`platform`: pull validated / rejected pothole detections from the VIASafe API (optional).

What the API exposes (backend/app/api/routes/detections.py, datasets.py):
  GET /detections/labels/dataset?detection_type=pothole&skip&limit   validated/corrected labels -> clean crop_url
  GET /detections/rejected/export?format=json&type=pothole             rejected detections -> crop_url, bbox,
                                                                       image_url, rejection_code
  POST /datasets/export                                                 versioned snapshot in MinIO (crops only)
These legacy endpoints only give the clean *crops* (crop CLASSIFIER data: pothole / not_pothole folders).
Detector data (clean frames + YOLO labels of every decision) comes from `platform-pull` (export/platform_pull.py).
Auth: a user session token (Authorization: Bearer) and/or an API client key (X-API-Key).
"""
from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from pathlib import Path

from ..common.io import write_csv, write_json

LOG = logging.getLogger("potholeds.platform")


def _headers(token: str | None, api_key: str | None) -> dict:
    h = {"Accept": "application/json"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    if api_key:
        h["X-API-Key"] = api_key
    return h


def abs_url(base: str, u: str | None) -> str | None:
    if not u:
        return None
    if u.startswith(("http://", "https://")):
        return u
    return base.rstrip("/") + "/" + u.lstrip("/")


def _get(url: str, headers: dict, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - user-supplied API URL
        return r.read()


def rows_to_samples(validated: list[dict], rejected: list[dict], base: str) -> list[dict]:
    """Normalise both endpoints to {id, label, crop_url, source, extra} (pure)."""
    out = []
    for v in validated:
        lab = "pothole" if str(v.get("label", "")).lower() == "pothole" else "not_pothole"
        out.append({"id": v.get("detection_id") or v.get("id"), "label": lab, "crop_url": abs_url(base, v.get("crop_url")),
                    "source": "validated", "confidence": v.get("model_confidence"), "reason": ""})
    for r in rejected:
        out.append({"id": r.get("id"), "label": "not_pothole", "crop_url": abs_url(base, r.get("crop_url")),
                    "source": "rejected", "confidence": r.get("confidence"), "reason": r.get("rejection_code") or ""})
    return [s for s in out if s["crop_url"] and s["id"]]


def pull(base: str, out: Path, *, token: str | None = None, api_key: str | None = None, page: int = 200,
         download: bool = True) -> dict:
    h = _headers(token, api_key)
    validated, skip = [], 0
    while True:
        q = urllib.parse.urlencode({"detection_type": "pothole", "skip": skip, "limit": page})
        batch = json.loads(_get(f"{base.rstrip('/')}/detections/labels/dataset?{q}", h))
        validated += batch
        if len(batch) < page:
            break
        skip += page
    rejected = json.loads(_get(f"{base.rstrip('/')}/detections/rejected/export?format=json&type=pothole", h))
    samples = rows_to_samples(validated, rejected, base)
    ok = 0
    if download:
        for s in samples:
            dst = out / "crops" / s["label"] / f"{s['source']}_{s['id']}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                ok += 1
                continue
            try:
                dst.write_bytes(_get(s["crop_url"], h))
                ok += 1
            except Exception as e:  # noqa: BLE001
                LOG.warning("crop %s: %s", s["crop_url"], e)
    write_csv(out / "platform_manifest.csv", samples)
    summ = {"validated": len(validated), "rejected": len(rejected), "samples": len(samples), "downloaded": ok,
            "pothole": sum(s["label"] == "pothole" for s in samples),
            "not_pothole": sum(s["label"] == "not_pothole" for s in samples)}
    write_json(out / "platform_summary.json", summ)
    return summ
