"""`server-ls-pull`: frames of the platform's own Label Studio project (VIASafe – <type>, filled by the
console's Training data → "Send to Label Studio") for an export.

The project's JSON export (one task per frame: data.image = the platform's signed image URL,
data.frame_key = '<video>__z003__t00012345') is read; every ANNOTATED frame is downloaded once into
work/server_ls/<type>/images/<frame_key>.jpg and listed in work/server_ls/<type>/frames.csv, so that
`export` finds it (ls_export.known_frames). Unannotated / cancelled tasks are skipped.

    python -m potholeds server-ls-pull ls_export.json --type pothole
    python -m potholeds export ls_export.json --type pothole --classes pothole,degraded_road
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
import time
import urllib.request
from pathlib import Path

from ..common.io import write_csv

KEY = re.compile(r"^(?P<video>.+?)__(?P<seg>[zn]\d+)__t(?P<t>\d+)$")


def _annotated(task: dict) -> bool:
    return any(not a.get("was_cancelled") for a in task.get("annotations") or [])


def frame_row(key: str, path: str) -> dict:
    m = KEY.match(key)
    video = m.group("video") if m else key
    seg = m.group("seg") if m else ""
    return {"stem": key, "file": f"{key}.jpg", "path": path, "video": video, "video_id": video,
            "t": round(int(m.group("t")) / 1000, 3) if m else "", "kind": "negative" if seg.startswith("n") else "zone",
            "seg": f"{video}__{seg}" if seg else video}


def _get(url: str, dst: Path, tries: int = 4) -> bool:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "viasafe-dataset"}),
                                        timeout=60) as r:
                data = r.read()
            if not data[:3] == b"\xff\xd8\xff":
                return False
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dst)
            return True
        except Exception as e:                              # 404 = frame gone on the platform
            if "404" in str(e):
                return False
            time.sleep(2 * (k + 1))
    return False


def pull(ls_json: Path, work: Path, det_type: str = "pothole", workers: int = 8) -> dict:
    tasks = json.loads(Path(ls_json).read_text())
    if isinstance(tasks, dict):                              # an export of several projects: {title: {tasks}}
        tasks = [t for p in tasks.values() for t in (p.get("tasks") if isinstance(p, dict) else p)]
    base = work / "server_ls" / det_type
    img = base / "images"
    img.mkdir(parents=True, exist_ok=True)
    todo, rows, skipped = [], [], 0
    for t in tasks:
        d = t.get("data", {})
        key = d.get("frame_key") or d.get("stem")
        if not key or not _annotated(t):
            skipped += 1
            continue
        dst = img / f"{key}.jpg"
        rows.append(frame_row(key, str(dst.relative_to(work))))
        if not dst.exists():
            todo.append((d["image"], dst))
    failed = []
    with cf.ThreadPoolExecutor(workers) as ex:
        for (url, dst), ok in zip(todo, ex.map(lambda x: _get(*x), todo)):
            if not ok:
                failed.append(dst.stem)
    rows = [r for r in rows if r["stem"] not in set(failed)]
    write_csv(base / "frames.csv", rows)
    summary = {"tasks": len(tasks), "annotated": len(rows) + len(failed), "downloaded": len(todo) - len(failed),
               "already_here": len(rows) - (len(todo) - len(failed)), "failed": failed[:50], "n_failed": len(failed),
               "skipped_unannotated": skipped, "frames_csv": str(base / "frames.csv")}
    (base / "pull_summary.json").write_text(json.dumps(summary, indent=1))
    return summary
