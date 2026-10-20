"""`labelstudio setup`: create the project, connect the local-files storage and import the prelabel tasks
through the Label Studio REST API (optional - the README describes the same steps in the UI).

Token: Account & Settings -> Personal Access Token (JWT refresh token, exchanged at /api/token/refresh)
or a legacy token (sent as 'Token <key>')."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

from ..common.paths import KIT_DIR

STORAGE_PATH = "/label-studio/files/frames"
PLATFORM_STORAGE_PATH = "/label-studio/files/platform"


class LS:
    def __init__(self, url: str, token: str):
        self.url = url.rstrip("/")
        if token.count(".") == 2:      # personal access token (JWT refresh token)
            acc = self._req("POST", "/api/token/refresh", {"refresh": token}, auth=None)["access"]
            self.auth = f"Bearer {acc}"
        else:
            self.auth = f"Token {token}"

    def _req(self, method: str, path: str, body=None, auth: str | None = "self"):
        data = json.dumps(body).encode() if body is not None else None
        h = {"Content-Type": "application/json", "Accept": "application/json"}
        if auth == "self":
            h["Authorization"] = self.auth
        req = urllib.request.Request(self.url + path, data=data, headers=h, method=method)
        try:
            with urllib.request.urlopen(req, timeout=300) as r:  # noqa: S310 - local Label Studio
                txt = r.read()
        except urllib.error.HTTPError as e:
            raise SystemExit(f"{method} {path}: HTTP {e.code} {e.read()[:300]!r}") from e
        return json.loads(txt) if txt else {}

    def get(self, p):
        return self._req("GET", p)

    def post(self, p, b):
        return self._req("POST", p, b)


def setup(url: str, token: str | None, work: Path, title: str) -> dict:
    if not token:
        raise SystemExit("--token is required (Label Studio: Account & Settings -> Personal Access Token)")
    tasks_file = work / "prelabel" / "labelstudio_tasks.json"
    if not tasks_file.exists():
        raise SystemExit(f"{tasks_file} missing - run prelabel first")
    ls = LS(url, token)
    projects = ls.get("/api/projects?page_size=100")
    projects = projects.get("results", projects) if isinstance(projects, dict) else projects
    proj = next((p for p in projects if p.get("title") == title), None)
    if proj is None:
        proj = ls.post("/api/projects", {"title": title, "label_config": (KIT_DIR / "labelstudio" / "label_config.xml").read_text(),
                                         "description": "Cameroon dashcam frames pre-labelled by the old detector + classifier v1"})
    pid = proj["id"]
    st = ls.get(f"/api/storages/localfiles?project={pid}")
    if not any(s.get("path") == STORAGE_PATH for s in st):
        ls.post("/api/storages/localfiles", {"project": pid, "title": "frames", "path": STORAGE_PATH,
                                             "use_blob_urls": True, "regex_filter": r".*\.jpg"})
    n_before = ls.get(f"/api/projects/{pid}").get("task_number", 0)
    imported = 0
    if n_before == 0:
        tasks = json.loads(tasks_file.read_text())
        r = ls.post(f"/api/projects/{pid}/import", tasks)
        imported = r.get("task_count", len(tasks))
    return {"project_id": pid, "url": f"{url.rstrip('/')}/projects/{pid}", "tasks_before": n_before, "imported": imported,
            "note": "storage NOT synced on purpose (tasks come from the import, sync would duplicate them)"}


def _all_task_stems(ls: LS, pid: int) -> set[str]:
    stems, page = set(), 1
    while True:
        r = ls.get(f"/api/tasks?project={pid}&page={page}&page_size=500")
        tasks = r.get("tasks", []) if isinstance(r, dict) else r
        for t in tasks:
            stem = (t.get("data") or {}).get("stem")
            if stem:
                stems.add(stem)
        if len(tasks) < 500:
            return stems
        page += 1


def setup_platform(url: str, token: str | None, work: Path, det_type: str, title: str | None = None) -> dict:
    """Project '<VIASafe <type> - platform review>' with the type's classes, local storage on
    /label-studio/files/platform (not synced), import of the platform-pull tasks not yet in the project
    (re-run after each pull: only new frames are added)."""
    if not token:
        raise SystemExit("--token is required (Label Studio: Account & Settings -> Personal Access Token)")
    base = work / "platform" / det_type
    tasks_file = base / "labelstudio_tasks.json"
    if not tasks_file.exists():
        raise SystemExit(f"{tasks_file} missing - run platform-pull --type {det_type} first")
    title = title or f"VIASafe {det_type} - platform review"
    ls = LS(url, token)
    projects = ls.get("/api/projects?page_size=100")
    projects = projects.get("results", projects) if isinstance(projects, dict) else projects
    proj = next((p for p in projects if p.get("title") == title), None)
    if proj is None:
        proj = ls.post("/api/projects", {"title": title, "label_config": (base / "label_config.xml").read_text(),
                                         "description": f"VIASafe platform {det_type} frames: adjust the boxes "
                                                        "(predictions = the platform's current label)"})
    pid = proj["id"]
    st = ls.get(f"/api/storages/localfiles?project={pid}")
    if not any(s.get("path") == PLATFORM_STORAGE_PATH for s in st):
        ls.post("/api/storages/localfiles", {"project": pid, "title": "platform", "path": PLATFORM_STORAGE_PATH,
                                             "use_blob_urls": True, "regex_filter": r".*\.jpg"})
    have = _all_task_stems(ls, pid)
    tasks = [t for t in json.loads(tasks_file.read_text()) if t["data"]["stem"] not in have]
    imported = 0
    if tasks:
        r = ls.post(f"/api/projects/{pid}/import", tasks)
        imported = r.get("task_count", len(tasks))
    return {"project_id": pid, "url": f"{url.rstrip('/')}/projects/{pid}", "tasks_before": len(have),
            "imported": imported, "note": "storage NOT synced on purpose (tasks come from the import)"}
