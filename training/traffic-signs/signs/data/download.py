"""Stage 1 - resumable downloads (HTTP range), size checks, safe extraction; Open Images via signs.openimages.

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
import tarfile
import zipfile
from pathlib import Path
from typing import Callable

import requests

from ..common import fmt_bytes, fmt_dur, path, read_json, write_json_atomic
from ..common.notify import Notifier, kv_table

LOG = logging.getLogger("signs.download")
KAGGLE_DL = "https://www.kaggle.com/api/v1/datasets/download/{ref}"
UA = {"User-Agent": "viasafe-signs-trainer/1.0"}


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
                 min_interval_s: float = 300, unit: str = "bytes"):
        self.n, self.source, self.meta_path = notifier, source, meta_path
        self.fmt = fmt_bytes if unit == "bytes" else (lambda v: f"{int(v)} {unit}")
        self.rate_fmt = (lambda r: f"{fmt_bytes(r)}/s") if unit == "bytes" else (lambda r: f"{r:.1f} {unit}/s")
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
        LOG.info("%s: %.0f %% (%s / %s)", self.source, pct, self.fmt(done), self.fmt(total))
        if self.n:
            t, h = kv_table({"source": self.source, "progress": f"{m} %", "downloaded": self.fmt(done),
                             "total": self.fmt(total), "speed": self.rate_fmt(rate),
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


def safe_extract_tar(tpath: Path, out: Path) -> int:
    """Extract a tar(.gz/.bz2) with path-traversal and link protection. Idempotent via '.extracted'."""
    marker = out / ".extracted"
    if marker.exists():
        return int(marker.read_text().strip() or 0)
    out.mkdir(parents=True, exist_ok=True)
    root = out.resolve()
    n = 0
    with tarfile.open(tpath) as t:
        for m in t:
            target = (out / m.name).resolve()
            if not str(target).startswith(str(root) + os.sep) or m.issym() or m.islnk() or m.isdev():
                if not m.isdir():
                    LOG.warning("skipping unsafe tar member: %s", m.name)
                continue
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not m.isfile():
                continue
            if target.exists() and target.stat().st_size == m.size:
                n += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".tmp")
            src = t.extractfile(m)
            with src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            os.replace(tmp, target)
            n += 1
    marker.write_text(str(n))
    return n


# ----------------------------------------------------------------------------- archive sources (GTSRB, DFG)
def fetch_archive(cfg: dict, source: str, key: str, spec: dict, notifier: Notifier | None) -> dict:
    """Download one archive (resumable, size-checked, progress mails) and extract it into extracted/<key>/."""
    raw = path(cfg, "raw_dir") / source
    raw.mkdir(parents=True, exist_ok=True)
    out = raw / "extracted" / key
    if (out / ".extracted").exists():
        return {"file": key, "status": "cached", "files": int((out / ".extracted").read_text() or 0)}
    dcfg, ncfg = cfg.get("download", {}), cfg.get("notify", {})
    url = spec["url"]
    archive = raw / spec.get("filename", url.rstrip("/").split("/")[-1])
    meta_path = archive.with_name(archive.name + ".meta.json")
    meta = read_json(meta_path, {}) or {}
    size = spec.get("size")
    if not meta.get("start_mail_sent") and notifier and (size or 0) > 50 << 20:
        t, h = kv_table({"source": source, "file": archive.name, "url": url,
                         "expected size": fmt_bytes(size) if size else "unknown"}, f"Download started: {source}")
        notifier.send(f"download {source}/{archive.name} started", t, h)
        meta["start_mail_sent"] = True
        write_json_atomic(meta_path, meta)
    pm = ProgressMailer(notifier if (size or 0) > 50 << 20 else None, f"{source}/{archive.name}", meta_path,
                        ncfg.get("download_milestones", [25, 50, 75, 100]), ncfg.get("download_min_interval_s", 300))
    t0 = time.time()
    try:
        http_download(url, archive, expected_size=size, md5=spec.get("md5"), progress=pm,
                      chunk_mb=int(dcfg.get("chunk_mb", 8)), timeout_s=int(dcfg.get("timeout_s", 60)),
                      max_retries=int(dcfg.get("max_retries", 50)))
    except RuntimeError as e:
        if "size mismatch" in str(e):
            raise RuntimeError(f"{e} - the server file changed; update sources.{source}.files.{key}.size "
                               "in config.yaml after checking it") from None
        raise
    LOG.info("extracting %s ...", archive.name)
    if zipfile.is_zipfile(archive):
        n = safe_extract_zip(archive, out, verify_crc=bool(dcfg.get("verify_zip_crc", False)))
    elif tarfile.is_tarfile(archive):
        n = safe_extract_tar(archive, out)
    else:
        raise RuntimeError(f"{archive.name} is neither a zip nor a tar archive")
    nbytes = archive.stat().st_size
    if dcfg.get("delete_archives_after_extract"):
        archive.unlink(missing_ok=True)
    return {"file": key, "status": "downloaded", "bytes": nbytes, "files": n, "seconds": round(time.time() - t0)}


def run(cfg: dict, notifier: Notifier | None) -> dict:
    from . import openimages

    t0 = time.time()
    results: dict = {}
    for name, src in cfg.get("sources", {}).items():
        if not src.get("enabled", True):
            LOG.info("source %s disabled", name)
            continue
        stype = src.get("type")
        if stype == "openimages":
            results[name] = openimages.download(cfg, name, src, notifier)
        elif stype in ("gtsrb", "dfg"):
            per = [fetch_archive(cfg, name, k, spec, notifier) for k, spec in src["files"].items()]
            results[name] = {"status": ",".join(sorted({p["status"] for p in per})),
                             "files": sum(p.get("files", 0) for p in per),
                             "bytes": sum(p.get("bytes", 0) for p in per)}
        elif stype == "local_crops":
            d = Path(src.get("local_crops_dir", ""))
            d = d if d.is_absolute() else Path(cfg["paths"]["work_dir"]) / d
            n = sum(1 for p in d.rglob("*") if p.is_file()) if d.is_dir() else 0
            if not n:
                LOG.warning("local_crops enabled but %s is empty/missing - it will be skipped", d)
            results[name] = {"status": "local", "files": n}
        elif stype in ("own_frames", "own_crops"):
            d = Path(src.get("own_dir", "data/own"))
            d = d if d.is_absolute() else Path(cfg["paths"]["work_dir"]) / d
            n = sum(1 for p in d.rglob("*.jpg")) if d.is_dir() else 0
            if not n:
                raise FileNotFoundError(f"source {name}: no exported data under {d} (see README, 'Own data')")
            results[name] = {"status": "local", "files": n}
        elif stype == "synthetic":
            results[name] = {"status": "generated at build_crops", "files": 0}
        else:
            raise ValueError(f"unknown source type {stype!r} for {name}")
    if notifier:
        rows = {k: f"{v['status']}, {v.get('files', '?')} files"
                   + (f", {fmt_bytes(v['bytes'])}" if v.get("bytes") else "") for k, v in results.items()}
        rows["total time"] = fmt_dur(time.time() - t0)
        t, h = kv_table(rows, "Downloads complete")
        notifier.send("downloads complete", t, h)
    return results
