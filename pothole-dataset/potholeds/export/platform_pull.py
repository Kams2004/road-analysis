"""`platform-pull` / `platform-push`: box review of the VIASafe platform's live training data in Label Studio.

The platform keeps, for every decision on a detection, a clean frame + YOLO label (detector sample) and a padded
crop (classifier sample) - api docs/TRAINING-DATA.md. This module:

  pull   GET {api}/datasets/export?type=T&format=manifest  -> work/platform/<T>/
            images/<frame_key>.jpg  labels/<frame_key>.txt  crops/<class>/<detection_id>.jpg
            classes.txt  manifest.json  frames.csv (kit frame rows, `path` relative to work)  samples.csv
            labelstudio_tasks.json  (one task per frame, the platform boxes as predictions)
  push   Label Studio JSON export -> PUT {api}/datasets/frames/<T>/<frame_key>/labels  (frame -> box_reviewed)

frame_key = '<video>-<job8>__z<minute>__t<ms>' is a kit stem: `export` splits by video+job+minute groups.
Auth: --token = a user session token (POST /auth/login); not needed when the API runs with AUTH_ENFORCED=false.
"""
from __future__ import annotations

import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from ..common.io import read_csv, read_json, write_csv, write_json
from ..labels.convert import parse_yolo_txt, yolo_to_ls

LOG = logging.getLogger("potholeds.platform_pull")
LS_PREFIX = "/data/local-files/?d=platform/"
COLORS = ("#e53935", "#1e88e5", "#fdd835", "#43a047", "#8e24aa", "#fb8c00", "#00acc1", "#6d4c41")


def _headers(token: str | None, api_key: str | None, json_body: bool = False) -> dict:
    h = {"Accept": "application/json"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    if api_key:
        h["X-API-Key"] = api_key
    if json_body:
        h["Content-Type"] = "application/json"
    return h


def _req(url: str, headers: dict, method: str = "GET", body: bytes | None = None, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - user-supplied API URL
            return r.read()
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {url}: HTTP {e.code} {e.read()[:300]!r}") from e


# ── pure helpers (tested) ─────────────────────────────────────────────────────

def frame_row(f: dict, det_type: str, samples: list[dict] | None = None) -> dict:
    """Platform frame -> kit frames.csv row (`path` relative to the work dir); GPS of its first sample."""
    t = (f.get("video_time_s") or 0.0)
    gps = next((s for s in samples or [] if s.get("latitude") is not None), {})
    return {"stem": f["frame_key"], "file": f"{f['frame_key']}.jpg",
            "path": f"platform/{det_type}/images/{f['frame_key']}.jpg", "video": f.get("job_id", ""),
            "video_id": f["frame_key"].split("__")[0], "t": t, "kind": "platform", "seg": f.get("group_key", ""),
            "frame_index": f.get("frame_number"), "width": f.get("image_width"), "height": f.get("image_height"),
            "lat": gps.get("latitude", ""), "lon": gps.get("longitude", ""), "review_status": f.get("review_status"),
            "n_boxes": f.get("n_boxes", 0)}


def label_config(classes: list[str]) -> str:
    """Label Studio config for a platform detection type (one RectangleLabels per class)."""
    labels = "\n".join(f'    <Label value="{c}" background="{COLORS[i % len(COLORS)]}"/>' for i, c in enumerate(classes))
    return ("<View>\n  <Header value=\"$info\" size=\"6\"/>\n"
            "  <Image name=\"image\" value=\"$image\" zoom=\"true\" zoomControl=\"true\" rotateControl=\"false\" "
            "brightnessControl=\"true\" contrastControl=\"true\"/>\n"
            "  <RectangleLabels name=\"label\" toName=\"image\" strokeWidth=\"2\" opacity=\"0.25\">\n"
            f"{labels}\n  </RectangleLabels>\n</View>\n")


def task_for(f: dict, det_type: str, classes: list[str], samples: list[dict]) -> dict:
    """One Label Studio task per platform frame, its current label boxes as the prediction."""
    W, H = int(f.get("image_width") or 0), int(f.get("image_height") or 0)
    decisions = ", ".join(f"{s['decision']}{'(' + s['reason_code'] + ')' if s.get('reason_code') else ''}"
                          f"{' by system' if s.get('decided_by') == 'system' else ''}" for s in samples)
    info = (f"{f['frame_key']}  job {str(f.get('job_id', ''))[:8]}  t={float(f.get('video_time_s') or 0):.1f}s  "
            f"| platform: {f.get('n_boxes', 0)} box(es); decisions: {decisions or '-'}  | {f.get('review_status')}")
    res = []
    for i, b in enumerate(f.get("labels") or []):
        v = {k: round(x, 4) for k, x in yolo_to_ls(b["cx"], b["cy"], b["w"], b["h"]).items()}
        idx = int(b.get("class_index", 0))
        v["rectanglelabels"] = [b.get("class_name") or (classes[idx] if idx < len(classes) else det_type)]
        res.append({"id": f"p{i}", "type": "rectanglelabels", "from_name": "label", "to_name": "image",
                    "original_width": W, "original_height": H, "image_rotation": 0, "value": v})
    return {"data": {"image": f"{LS_PREFIX}{det_type}/images/{f['frame_key']}.jpg", "stem": f["frame_key"],
                     "detection_type": det_type, "job_id": f.get("job_id"), "group": f.get("group_key"),
                     "t": f.get("video_time_s"), "info": info},
            "predictions": [{"model_version": "viasafe-platform", "score": 1.0, "result": res}]}


def review_boxes(entry: dict, classes: list[str]) -> list[dict]:
    """Parsed LS annotation ({"boxes": [(cx,cy,w,h)], "classes": [idx]}) -> API body boxes."""
    cls = entry.get("classes") or [0] * len(entry["boxes"])
    return [{"class_name": classes[c], "cx": round(b[0], 6), "cy": round(b[1], 6), "w": round(b[2], 6),
             "h": round(b[3], 6)} for c, b in zip(cls, entry["boxes"])]


# ── pull ─────────────────────────────────────────────────────────────────────

def pull(base: str, work: Path, det_type: str = "pothole", *, token: str | None = None, api_key: str | None = None,
         since: str | None = None, review_status: str | None = None, decided_by: str | None = None,
         crops: bool = True) -> dict:
    base = base.rstrip("/")
    h = _headers(token, api_key)
    q = {"type": det_type, "format": "manifest"}
    q.update({k: v for k, v in (("since", since), ("review_status", review_status), ("decided_by", decided_by)) if v})
    man = json.loads(_req(f"{base}/datasets/export?{urllib.parse.urlencode(q)}", h))
    out = work / "platform" / det_type
    for d in ("images", "labels", "crops"):
        (out / d).mkdir(parents=True, exist_ok=True)
    classes = man["classes"]
    (out / "classes.txt").write_text("\n".join(classes) + "\n")
    st = {"frames": 0, "images_downloaded": 0, "boxes": 0, "background": 0, "crops": 0, "crops_downloaded": 0,
          "samples": len(man["samples"]), "failed": []}
    by_frame: dict[str, list[dict]] = {}
    for s in man["samples"]:
        by_frame.setdefault(s["frame_key"], []).append(s)
    # merge with earlier pulls (--since pulls only the changed frames)
    old = {r["stem"]: r for r in read_csv(out / "frames.csv")} if (out / "frames.csv").exists() else {}
    prev = read_json(out / "manifest.json", {}) or {}
    frames = {f["frame_key"]: f for f in prev.get("frames", [])}
    for f in man["frames"]:
        key = f["frame_key"]
        img = out / "images" / f"{key}.jpg"
        if f.get("image_url") and (not img.exists() or key not in frames or frames[key].get("updated_at") != f.get("updated_at")):
            try:
                img.write_bytes(_req(base + f["image_url"], h))
                st["images_downloaded"] += 1
            except SystemExit as e:
                st["failed"].append(str(e))
                continue
        lines = "".join(f"{b['class_index']} {b['cx']:.6f} {b['cy']:.6f} {b['w']:.6f} {b['h']:.6f}\n"
                        for b in f.get("labels") or [])
        (out / "labels" / f"{key}.txt").write_text(lines)
        frames[key] = f
        old[key] = frame_row(f, det_type, by_frame.get(key))
        st["frames"] += 1
        st["boxes"] += len(f.get("labels") or [])
        st["background"] += 0 if f.get("labels") else 1
    if crops:
        for s in man["samples"]:
            if not s.get("crop_url"):
                continue
            dst = out / "crops" / s["classifier_class"] / f"{s['id']}.jpg"
            st["crops"] += 1
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                dst.write_bytes(_req(base + s["crop_url"], h))
                st["crops_downloaded"] += 1
            except SystemExit as e:
                st["failed"].append(str(e))
    write_csv(out / "frames.csv", list(old.values()))
    prev_samples = {s["id"]: s for s in prev.get("samples", [])}
    prev_samples.update({s["id"]: s for s in man["samples"]})
    write_json(out / "manifest.json", {**man, "frames": list(frames.values()), "samples": list(prev_samples.values())})
    write_csv(out / "samples.csv", list(prev_samples.values()))
    all_samples: dict[str, list[dict]] = {}
    for s in prev_samples.values():
        all_samples.setdefault(s["frame_key"], []).append(s)
    tasks = [task_for(f, det_type, classes, all_samples.get(k, [])) for k, f in sorted(frames.items())
             if (out / "images" / f"{k}.jpg").exists()]
    write_json(out / "labelstudio_tasks.json", tasks)
    (out / "label_config.xml").write_text(label_config(classes))
    st.update(classes=classes, tasks=len(tasks), out=str(out), frames_total=len(frames))
    write_json(out / "pull_summary.json", st)
    return st


# ── push ─────────────────────────────────────────────────────────────────────

def push(base: str, work: Path, ls_export: Path, det_type: str = "pothole", *, token: str | None = None,
         api_key: str | None = None, reviewer: str | None = None, dry_run: bool = False) -> dict:
    from .ls_export import load_export

    out = work / "platform" / det_type
    classes = [c for c in (out / "classes.txt").read_text().splitlines() if c.strip()]
    known = {r["stem"] for r in read_csv(out / "frames.csv")}
    labels, st = load_export(Path(ls_export), known, classes)
    h = _headers(token, api_key, json_body=True)
    res = {"parse": st, "pushed": 0, "skipped_not_platform": 0, "boxes": 0, "frames": []}
    for stem, entry in sorted(labels.items()):
        if stem not in known:
            res["skipped_not_platform"] += 1
            continue
        boxes = review_boxes(entry, classes)
        who = reviewer or entry.get("annotator")
        if isinstance(who, int):                      # LS JSON export: completed_by = user id
            who = f"labelstudio-user-{who}"
        body = {"boxes": boxes, **({"reviewer": str(who)} if who else {})}
        if not dry_run:
            _req(f"{base.rstrip('/')}/datasets/frames/{det_type}/{urllib.parse.quote(stem)}/labels", h, "PUT",
                 json.dumps(body).encode())
        res["pushed"] += 1
        res["boxes"] += len(boxes)
        res["frames"].append(stem)
    res["frames"] = res["frames"][:20]
    return res
