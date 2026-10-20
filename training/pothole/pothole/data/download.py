"""Stage download - resumable downloads (HTTP range / Kaggle REST), size + checksum checks, safe extraction.

Layout:  <raw_dir>/<source>/<archive>          downloaded archive (".part" while incomplete)
         <raw_dir>/<source>/<archive>.meta.json  expected size, mails already sent
         <raw_dir>/<source>/extracted/          archive content (".extracted" marker when complete)
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Callable

import requests

from ..common import fmt_bytes, fmt_dur, path, read_json, write_json_atomic
from ..common.notify import Notifier, kv_table

LOG = logging.getLogger("pothole.download")
KAGGLE_DL = "https://www.kaggle.com/api/v1/datasets/download/{ref}"
UA = {"User-Agent": "viasafe-pothole-trainer/1.0"}


# ----------------------------------------------------------------------------- credentials
def kaggle_credentials() -> tuple[str, str] | None:
    u, k = os.environ.get("KAGGLE_USERNAME", "").strip(), os.environ.get("KAGGLE_KEY", "").strip()
    if u and k:
        return u, k
    cands = []
    if os.environ.get("KAGGLE_CONFIG_DIR"):
        cands.append(Path(os.environ["KAGGLE_CONFIG_DIR"]) / "kaggle.json")
    cands += [Path("/run/secrets/kaggle.json"), Path.home() / ".kaggle" / "kaggle.json",
              Path.home() / ".config" / "kaggle" / "kaggle.json"]
    for c in cands:
        try:
            j = json.loads(c.read_text())
            if j.get("username") and j.get("key"):
                return j["username"], j["key"]
        except (OSError, ValueError):
            continue
    return None


# ----------------------------------------------------------------------------- progress mails
class ProgressMailer:
    """Sends mails when byte progress crosses milestones (25/50/75/100 %), throttled, resumable."""

    def __init__(self, notifier: Notifier | None, source: str, meta_path: Path, milestones=(25, 50, 75, 100),
                 min_interval_s: float = 300):
        self.n, self.source, self.meta_path = notifier, source, meta_path
        self.milestones = sorted(milestones)
        self.min_interval = min_interval_s
        self.meta = read_json(meta_path, {}) or {}
        self.sent = set(self.meta.get("milestones_sent", []))
        self.last_mail = 0.0
        self.t0 = time.time()
        self.start_bytes: int | None = None

    def __call__(self, done: int, total: int | None) -> None:
        if not total:
            return
        if self.start_bytes is None:
            self.start_bytes = done
        pct = 100.0 * done / total
        reached = [m for m in self.milestones if pct >= m and m not in self.sent]
        if not reached:
            return
        m = max(reached)
        now = time.time()
        if m != 100 and now - self.last_mail < self.min_interval:
            return
        el = now - self.t0
        rate = (done - (self.start_bytes or 0)) / el if el > 0 else 0
        eta = (total - done) / rate if rate > 0 else None
        self.sent.update(reached)
        self.meta["milestones_sent"] = sorted(self.sent)
        write_json_atomic(self.meta_path, self.meta)
        self.last_mail = now
        LOG.info("%s: %.0f %% (%s / %s)", self.source, pct, fmt_bytes(done), fmt_bytes(total))
        if self.n:
            t, h = kv_table({"source": self.source, "progress": f"{m} %", "downloaded": fmt_bytes(done),
                             "total": fmt_bytes(total), "speed": f"{fmt_bytes(rate)}/s",
                             "elapsed (this run)": fmt_dur(el), "ETA": fmt_dur(eta)}, f"Download {self.source}: {m} %")
            self.n.send(f"download {self.source} {m}%", t, h)


# ----------------------------------------------------------------------------- HTTP
def file_md5(p: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.md5()  # noqa: S324 - checksum published by Zenodo, not security
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def http_download(url: str | Callable[[], str], dest: Path, *, expected_size: int | None = None,
                  md5: str | None = None, auth=None, progress: Callable[[int, int | None], None] | None = None,
                  chunk_mb: int = 8, timeout_s: int = 60, max_retries: int = 50, backoff_cap: float = 300,
                  sleep=time.sleep) -> Path:
    """Resumable download to `dest` (via dest.part). `url` may be a callable returning a fresh URL
    (e.g. signed URLs that expire). Raises RuntimeError on final failure or checksum mismatch."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        if progress:
            progress(dest.stat().st_size, dest.stat().st_size)
        return dest
    total = expected_size
    attempt = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if total is not None and have == total:
            break
        if total is not None and have > total:
            LOG.warning("%s larger than expected, restarting", part)
            part.unlink()
            have = 0
        headers = dict(UA)
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            u = url() if callable(url) else url
            with requests.get(u, headers=headers, stream=True, timeout=timeout_s, auth=auth,
                              allow_redirects=True) as r:
                if r.status_code == 416 and have:
                    # range not satisfiable: we already have everything
                    total = total or have
                    break
                if r.status_code in (401, 403):
                    raise PermissionError(f"HTTP {r.status_code} for download (check credentials / licence acceptance)")
                r.raise_for_status()
                if have and r.status_code == 200:
                    LOG.warning("server ignored Range header - restarting from 0")
                    have = 0
                    mode = "wb"
                else:
                    mode = "ab" if have else "wb"
                if r.status_code == 206:
                    cr = r.headers.get("Content-Range", "")
                    if "/" in cr and cr.rsplit("/", 1)[1].isdigit():
                        total = total or int(cr.rsplit("/", 1)[1])
                elif r.headers.get("Content-Length", "").isdigit():
                    total = total or int(r.headers["Content-Length"])
                done = have
                with open(part, mode) as f:
                    for block in r.iter_content(chunk_size=chunk_mb << 20):
                        if not block:
                            continue
                        f.write(block)
                        done += len(block)
                        if progress:
                            progress(done, total)
                attempt = 0
                if total is None:  # unknown size and stream ended cleanly
                    total = done
        except PermissionError:
            raise
        except (requests.RequestException, OSError) as e:
            attempt += 1
            if attempt > max_retries:
                raise RuntimeError(f"download failed after {max_retries} retries: {e}") from e
            wait = min(backoff_cap, 2 ** min(attempt, 10))
            LOG.warning("download error (%s), retry %d/%d in %ss", e, attempt, max_retries, wait)
            sleep(wait)
            continue
        have = part.stat().st_size
        if total is not None and have < total:
            attempt += 1
            if attempt > max_retries:
                raise RuntimeError(f"download incomplete after {max_retries} retries ({have}/{total})")
            LOG.warning("connection closed early (%s/%s), resuming", have, total)
            sleep(min(backoff_cap, 2 ** min(attempt, 10)))
            continue
        break
    size = part.stat().st_size
    if expected_size is not None and size != expected_size:
        raise RuntimeError(f"size mismatch for {dest.name}: {size} != {expected_size}")
    if md5:
        LOG.info("verifying md5 of %s ...", dest.name)
        got = file_md5(part)
        if got.lower() != md5.lower():
            bad = part.with_name(part.name + ".bad")
            os.replace(part, bad)
            raise RuntimeError(f"md5 mismatch for {dest.name}: {got} != {md5} (moved to {bad.name}, rerun to retry)")
    os.replace(part, dest)
    if progress:
        progress(size, size)
    return dest


# ----------------------------------------------------------------------------- extraction
def safe_extract_zip(zpath: Path, out: Path, verify_crc: bool = False) -> int:
    """Extract a zip with zip-slip protection. Idempotent via a '.extracted' marker."""
    marker = out / ".extracted"
    if marker.exists():
        return int(marker.read_text().strip() or 0)
    out.mkdir(parents=True, exist_ok=True)
    root = out.resolve()
    n = 0
    with zipfile.ZipFile(zpath) as z:
        if verify_crc:
            bad = z.testzip()
            if bad:
                raise RuntimeError(f"corrupt member in {zpath.name}: {bad}")
        for info in z.infolist():
            target = (out / info.filename).resolve()
            if not str(target).startswith(str(root) + os.sep) and target != root:
                LOG.warning("skipping unsafe path in archive: %s", info.filename)
                continue
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists() and target.stat().st_size == info.file_size:
                n += 1
                continue  # resume a crashed extraction
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".tmp")
            with z.open(info) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            os.replace(tmp, target)
            n += 1
    marker.write_text(str(n))
    return n


# ----------------------------------------------------------------------------- sources
def _zenodo_meta(src: dict) -> tuple[int | None, str | None]:
    size, md5 = src.get("size"), src.get("md5")
    api = src.get("record_api")
    if api:
        try:
            j = requests.get(api, timeout=30, headers=UA).json()
            for f in j.get("files", []):
                if f.get("key") == src.get("filename"):
                    size = int(f["size"])
                    ck = f.get("checksum", "")
                    if ck.startswith("md5:"):
                        md5 = ck[4:]
        except Exception as e:  # noqa: BLE001
            LOG.warning("could not query %s (%s), using config size/md5", api, e)
    return size, md5


def download_source(cfg: dict, name: str, src: dict, notifier: Notifier | None) -> dict:
    raw = path(cfg, "raw_dir") / name
    raw.mkdir(parents=True, exist_ok=True)
    extracted = raw / "extracted"
    dcfg = cfg.get("download", {})
    ncfg = cfg.get("notify", {})
    t0 = time.time()
    if (extracted / ".extracted").exists():
        LOG.info("%s already downloaded + extracted", name)
        return {"source": name, "status": "cached", "files": int((extracted / ".extracted").read_text() or 0)}

    stype = src.get("type")
    if stype == "local":
        # used by --smoke and for datasets copied by hand: <path> is used as-is
        p = Path(src["path"])
        if not p.exists():
            raise FileNotFoundError(p)
        if extracted.is_symlink() or extracted.exists():
            if extracted.is_symlink():
                extracted.unlink()
            else:
                shutil.rmtree(extracted)
        shutil.copytree(p, extracted)
        n = sum(1 for _ in extracted.rglob("*") if _.is_file())
        (extracted / ".extracted").write_text(str(n))
        return {"source": name, "status": "copied", "files": n}

    if stype == "kaggle":
        archive = raw / (src["dataset"].replace("/", "__") + ".zip")
        creds = kaggle_credentials()
        if not creds:
            raise RuntimeError("Kaggle credentials missing: set KAGGLE_USERNAME/KAGGLE_KEY in .env or provide kaggle.json")
        url = KAGGLE_DL.format(ref=src["dataset"])
        size, md5, auth = src.get("size"), None, creds
    elif stype == "http":
        archive = raw / src.get("filename", Path(src["url"]).name)
        size, md5 = _zenodo_meta(src)
        url, auth = src["url"], None
    else:
        raise ValueError(f"unknown source type {stype!r} for {name}")

    meta_path = archive.with_name(archive.name + ".meta.json")
    meta = read_json(meta_path, {}) or {}
    if not meta.get("start_mail_sent") and notifier:
        t, h = kv_table({"source": name, "url": url if stype == "http" else f"kaggle:{src['dataset']}",
                         "expected size": fmt_bytes(size) if size else "unknown (Kaggle)",
                         "destination": str(archive)}, f"Download started: {name}")
        notifier.send(f"download {name} started", t, h)
        meta["start_mail_sent"] = True
        write_json_atomic(meta_path, meta)
    pm = ProgressMailer(notifier, name, meta_path, ncfg.get("download_milestones", [25, 50, 75, 100]),
                        ncfg.get("download_min_interval_s", 300))
    LOG.info("downloading %s -> %s", name, archive)
    try:
        http_download(url, archive, expected_size=size, md5=md5, auth=auth, progress=pm,
                      chunk_mb=int(dcfg.get("chunk_mb", 8)), timeout_s=int(dcfg.get("timeout_s", 60)),
                      max_retries=int(dcfg.get("max_retries", 50)))
    except PermissionError:
        if stype == "kaggle":
            raise RuntimeError("Kaggle refused the download (401/403): check KAGGLE_USERNAME/KAGGLE_KEY "
                               "and accept the dataset rules on kaggle.com if required") from None
        raise
    if not zipfile.is_zipfile(archive):
        raise RuntimeError(f"{archive.name} is not a valid zip archive")
    LOG.info("extracting %s ...", archive.name)
    n = safe_extract_zip(archive, extracted, verify_crc=bool(dcfg.get("verify_zip_crc", False)))
    if dcfg.get("delete_archives_after_extract"):
        archive.unlink(missing_ok=True)
    info = {"source": name, "status": "downloaded", "bytes": archive.stat().st_size if archive.exists() else size,
            "files": n, "seconds": round(time.time() - t0)}
    return info


def run(cfg: dict, notifier: Notifier | None) -> dict:
    t0 = time.time()
    results = {}
    for name, src in cfg.get("sources", {}).items():
        if not src.get("enabled", True):
            LOG.info("source %s disabled", name)
            continue
        results[name] = download_source(cfg, name, src, notifier)
    if notifier:
        rows = {k: f"{v['status']}, {v.get('files', '?')} files"
                   + (f", {fmt_bytes(v['bytes'])}" if v.get("bytes") else "")
                   + (f", {fmt_dur(v['seconds'])}" if v.get("seconds") else "") for k, v in results.items()}
        rows["total time"] = fmt_dur(time.time() - t0)
        t, h = kv_table(rows, "Downloads complete")
        notifier.send("downloads complete", t, h)
    return results
