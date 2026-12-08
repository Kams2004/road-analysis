"""CLI: python -m potholeds <command> [options]   (see README.md)"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

from .common import docker
from .common.paths import KIT_DIR, default_cls, default_det, work_dir

LOG = logging.getLogger("potholeds")
HEAVY = {"scan", "prelabel"}           # need ultralytics (+ PaddleOCR) -> API image
CV2_ONLY = {"extract", "rezone"}       # need cv2 only -> host if available, else API image


def _zone_args(ap):
    g = ap.add_argument_group("degraded zones")
    g.add_argument("--window", type=float, default=10.0, help="sliding window length, s (10)")
    g.add_argument("--min-hits", type=int, default=3, help="min frames with a kept box in a window (3)")
    g.add_argument("--min-ratio", type=float, default=0.25, help="min hit frames / frames in a window (0.25)")
    g.add_argument("--merge-gap", type=float, default=6.0, help="merge zones closer than this, s (6)")
    g.add_argument("--min-zone", type=float, default=2.0, help="drop zones shorter than this, s (2)")


def _model_args(ap):
    g = ap.add_argument_group("models / rules")
    g.add_argument("--det", default=None, help=f"detector weights (default: OLD detector {default_det()})")
    g.add_argument("--cls", default=None, help=f"crop classifier (default: {default_cls()})")
    g.add_argument("--det-imgsz", type=int, default=0, help="detector imgsz (default: card, else 640)")
    g.add_argument("--conf", type=float, default=0.25, help="detector confidence floor (0.25)")
    g.add_argument("--road-ymin", type=float, default=0.45)
    g.add_argument("--max-w", type=float, default=0.40)
    g.add_argument("--max-area", type=float, default=0.12)
    g.add_argument("--edge-max-w", type=float, default=0.25)
    g.add_argument("--cls-reject", type=float, default=None, help="classifier reject threshold (default: card 0.0738)")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="potholeds", description=__doc__)
    ap.add_argument("--work", default=None, help="work dir (default: ai/training/pothole-dataset/work)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="detect degraded zones in dashcam videos + HTML report")
    s.add_argument("videos", nargs="+")
    s.add_argument("--step", type=float, default=1.0, help="seconds between analysed frames (1.0)")
    s.add_argument("--ocr-every", type=float, default=2.0, help="seconds between OSD GPS reads (2.0)")
    s.add_argument("--no-ocr", action="store_true", help="do not read the OSD (no GPS, OSD check off)")
    s.add_argument("--force", action="store_true", help="scan even if the video looks like a non-road video")
    s.add_argument("--start", type=float, default=0.0)
    s.add_argument("--seconds", type=float, default=0.0, help="only this many seconds (0 = all)")
    s.add_argument("--no-thumbs", action="store_true")
    _model_args(s)
    _zone_args(s)

    r = sub.add_parser("rezone", help="recompute zones from existing timelines with other thresholds")
    r.add_argument("--videos", nargs="*", default=None, help="video ids or names (default: all)")
    _zone_args(r)

    sub.add_parser("report", help="rebuild zones.csv / zones.geojson / report.html from work/scan")

    e = sub.add_parser("extract", help="frames from degraded zones + clean-road negatives (deduplicated)")
    e.add_argument("--every", type=float, default=1.5, help="seconds between zone frames (1.5)")
    e.add_argument("--pad", type=float, default=1.0, help="extend zones by this many seconds each side (1)")
    e.add_argument("--neg-fraction", type=float, default=0.2, help="share of clean-road negatives (0.2)")
    e.add_argument("--neg-every", type=float, default=4.0, help="spacing of negative candidates, s (4)")
    e.add_argument("--max-dist", type=int, default=24, help="dHash Hamming distance (of 256) = duplicate (24)")
    e.add_argument("--max-per-zone", type=int, default=40)
    e.add_argument("--videos", nargs="*", default=None)
    e.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("prelabel", help="YOLO txt + Label Studio import JSON from the old detector + classifier")
    _model_args(p)

    x = sub.add_parser("export", help="Label Studio export -> group-split YOLO dataset")
    x.add_argument("ls_export", nargs="*", help="Label Studio export(s): JSON file, YOLO zip or extracted folder; "
                                                "several = merged (e.g. kit project + platform review project)")
    x.add_argument("--out", default=None, help="output dir (default: work/export/cameroon)")
    x.add_argument("--by", choices=["zone", "video"], default="zone", help="leakage group (zone)")
    x.add_argument("--seed", type=int, default=42)
    x.add_argument("--split", default="0.7,0.15,0.15", help="train,val,test ratios")
    x.add_argument("--from-prelabel", action="store_true", help="DEBUG: use unreviewed predictions as labels")
    x.add_argument("--from-platform", default=None, metavar="API_URL",
                   help="also pull validated/rejected pothole crops from the VIASafe API (classifier data)")
    x.add_argument("--token", default=None, help="platform: user session token (Bearer)")
    x.add_argument("--api-key", default=None, help="platform: API client key (X-API-Key)")
    x.add_argument("--type", default="pothole", help="detection type: pothole = kit frames + platform frames; "
                                                     "other types = platform frames only (classes.txt of the pull)")
    x.add_argument("--classes", default=None, help="class names in YOLO id order, comma-separated "
                                                   "(e.g. pothole,degraded_road) - overrides the default")

    sl = sub.add_parser("server-ls-pull", help="download the annotated frames of the platform's Label Studio "
                                               "project (its JSON export) for `export`")
    sl.add_argument("ls_export", help="JSON export of the project (VIASafe – <type>)")
    sl.add_argument("--type", default="pothole")
    sl.add_argument("--workers", type=int, default=8)

    pl = sub.add_parser("platform", help="pull validated/rejected pothole crops from the VIASafe API")
    pl.add_argument("url", help="API base URL, e.g. http://localhost:8080")
    pl.add_argument("--token", default=None)
    pl.add_argument("--api-key", default=None)
    pl.add_argument("--out", default=None, help="default: work/platform")
    pl.add_argument("--no-download", action="store_true")

    pp = sub.add_parser("platform-pull", help="pull the platform's live training data (clean frames + YOLO labels "
                                              "+ crops) and build Label Studio tasks for box review")
    pp.add_argument("--api", required=True, help="API base URL, e.g. http://localhost:8080")
    pp.add_argument("--token", default=None, help="user session token (POST /auth/login) - not needed when "
                                                  "AUTH_ENFORCED=false")
    pp.add_argument("--api-key", default=None)
    pp.add_argument("--type", default="pothole", help="pothole | speed_bump | traffic_sign | parked_vehicle")
    pp.add_argument("--since", default=None, help="only frames/samples changed since (ISO date-time)")
    pp.add_argument("--review-status", default=None, choices=["needs_box_review", "box_reviewed"])
    pp.add_argument("--decided-by", default=None, choices=["human", "system"])
    pp.add_argument("--no-crops", action="store_true", help="skip the classifier crops")

    pu = sub.add_parser("platform-push", help="send the boxes reviewed in Label Studio back to the platform "
                                              "(frames -> box_reviewed)")
    pu.add_argument("ls_export", help="Label Studio JSON export of the platform project")
    pu.add_argument("--api", required=True)
    pu.add_argument("--token", default=None)
    pu.add_argument("--api-key", default=None)
    pu.add_argument("--type", default="pothole")
    pu.add_argument("--reviewer", default=None, help="default: the Label Studio annotator")
    pu.add_argument("--dry-run", action="store_true")

    ls = sub.add_parser("labelstudio", help="Label Studio in Docker: up | down | status | logs | setup")
    ls.add_argument("action", choices=["up", "down", "status", "logs", "setup"])
    ls.add_argument("--token", default=None, help="setup: Label Studio access token (Account & Settings)")
    ls.add_argument("--url", default="http://localhost:8085")
    ls.add_argument("--title", default=None, help="project title (default: 'VIASafe potholes - Cameroon', "
                                                  "platform: 'VIASafe <type> - platform review')")
    ls.add_argument("--source", choices=["kit", "platform"], default="kit",
                    help="setup: kit prelabel tasks (default) or platform-pull tasks")
    ls.add_argument("--type", default="pothole", help="setup --source platform: detection type")

    a = sub.add_parser("all", help="scan + extract + prelabel")
    a.add_argument("videos", nargs="+")
    a.add_argument("--step", type=float, default=1.0)
    return ap


def _rules(a):
    from .detect.rules import Rules

    r = Rules(road_ymin=a.road_ymin, max_w=a.max_w, max_area=a.max_area, edge_max_w=a.edge_max_w)
    if a.cls_reject is not None:
        r.cls_reject = a.cls_reject
    return r


def _models(a):
    from .detect.models import PotholeModels

    rules = _rules(a)
    m = PotholeModels(a.det or default_det(), a.cls or default_cls(), det_imgsz=a.det_imgsz, conf=a.conf,
                      rules=rules if a.cls_reject is not None else None)
    if a.cls_reject is None:   # card threshold + CLI geometry
        for k in ("road_ymin", "max_w", "max_area", "edge_max_w"):
            setattr(m.rules, k, getattr(rules, k))
    return m


def _zp(a):
    from .scan.zones import ZoneParams

    return ZoneParams(window_s=a.window, min_hit_frames=a.min_hits, min_hit_ratio=a.min_ratio,
                      merge_gap_s=a.merge_gap, min_zone_s=a.min_zone)


def _inputs(a, raw: list[str]) -> list[Path]:
    """Existing files referenced on the command line + videos recorded by earlier scans (for extract)."""
    out = [Path(t) for t in raw if not t.startswith("-") and Path(t).exists()]
    for k in ("det", "cls"):
        v = getattr(a, k, None)
        if v:
            out += [Path(v), Path(str(v)[:-3] + ".json")]
    return [p for p in out if p.exists()]


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    ap = parser()
    a = ap.parse_args(raw)
    # own handler: PaddleOCR reconfigures the root logger when it is imported
    if not LOG.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        LOG.addHandler(h)
        LOG.setLevel(logging.INFO)
        LOG.propagate = False
    work = work_dir(a.work)

    if a.cmd == "all":
        for step in (["scan", *a.videos, "--step", str(a.step)], ["extract"], ["prelabel"]):
            rc = main((["--work", str(work)] if a.work else []) + step)
            if rc:
                return rc
        return 0

    if a.cmd in HEAVY | CV2_ONLY and docker.need_docker():
        use_docker = a.cmd in HEAVY or not _can_cv2()
        if use_docker:
            argv2 = [t for t in raw]
            if not a.work:
                argv2 = ["--work", str(work)] + argv2
            return docker.run(argv2, work=work, inputs=_inputs(a, raw) + _scan_videos(work))

    if a.cmd == "scan":
        from .osd.reader import OsdReader
        from .report.build import build
        from .scan.scanner import scan_video

        models = _models(a)
        osd = OsdReader(enabled=not a.no_ocr)
        for v in a.videos:
            try:
                scan_video(str(Path(v).resolve()), work / "scan", models, osd, step=a.step, ocr_every=a.ocr_every,
                           zp=_zp(a), force=a.force, start=a.start, seconds=a.seconds, thumbs=not a.no_thumbs)
            except OSError as e:
                LOG.error("%s: %s", v, e)
        print(json.dumps(build(work / "scan"), indent=1))
        return 0
    if a.cmd == "rezone":
        return rezone(work, a)
    if a.cmd == "report":
        from .report.build import build

        print(json.dumps(build(work / "scan"), indent=1))
        return 0
    if a.cmd == "extract":
        from .frames.extract import run

        st = run(work, every=a.every, pad=a.pad, neg_fraction=a.neg_fraction, neg_every=a.neg_every,
                 max_dist=a.max_dist, videos=a.videos, max_per_zone=a.max_per_zone, seed=a.seed)
        print(json.dumps(st, indent=1))
        return 0
    if a.cmd == "prelabel":
        from .labels.prelabel import run

        print(json.dumps(run(work, _models(a)), indent=1))
        return 0
    if a.cmd == "server-ls-pull":
        from .export import server_ls
        print(json.dumps(server_ls.pull(Path(a.ls_export), work, a.type, a.workers), indent=1))
        return 0

    if a.cmd == "export":
        from .export import ls_export

        r = [float(x) for x in a.split.split(",")]
        ratios = dict(zip(("train", "val", "test"), r))
        out = Path(a.out) if a.out else work / "export" / ("cameroon" if a.type == "pothole" else a.type)
        cfile = work / "platform" / a.type / "classes.txt"
        classes = ([c for c in cfile.read_text().splitlines() if c.strip()] if cfile.exists() and a.type != "pothole"
                   else ["pothole"])
        if a.classes:
            classes = [c.strip() for c in a.classes.split(",") if c.strip()]
        if a.from_prelabel:
            st = ls_export.from_prelabel(work, out, by=a.by, seed=a.seed, ratios=ratios)
        elif a.ls_export:
            st = ls_export.run(work, [Path(p) for p in a.ls_export], out, by=a.by, seed=a.seed, ratios=ratios,
                               det_type=a.type, classes=classes)
        elif not a.from_platform:
            ap.error("export needs a Label Studio export path (or --from-prelabel / --from-platform)")
            return 2
        else:
            st = None
        if st:
            print(json.dumps(st, indent=1))
            print(f"\ndataset: {out}\nai/training/pothole source group_regex: '{ls_export.group_regex()}'")
        if a.from_platform:
            from .export.platform import pull

            print(json.dumps(pull(a.from_platform, work / "platform", token=a.token, api_key=a.api_key), indent=1))
        return 0
    if a.cmd == "platform":
        from .export.platform import pull

        out = Path(a.out) if a.out else work / "platform"
        print(json.dumps(pull(a.url, out, token=a.token, api_key=a.api_key, download=not a.no_download), indent=1))
        return 0
    if a.cmd == "platform-pull":
        from .export.platform_pull import pull as ppull

        print(json.dumps(ppull(a.api, work, a.type, token=a.token, api_key=a.api_key, since=a.since,
                               review_status=a.review_status, decided_by=a.decided_by, crops=not a.no_crops), indent=1))
        print(f"\nnext: ./run.sh labelstudio up && ./run.sh labelstudio setup --source platform --type {a.type} --token <LS token>")
        return 0
    if a.cmd == "platform-push":
        from .export.platform_pull import push as ppush

        print(json.dumps(ppush(a.api, work, Path(a.ls_export), a.type, token=a.token, api_key=a.api_key,
                               reviewer=a.reviewer, dry_run=a.dry_run), indent=1))
        return 0
    if a.cmd == "labelstudio":
        if a.action == "setup":
            from .labels.ls_api import setup, setup_platform

            if a.source == "platform":
                print(json.dumps(setup_platform(a.url, a.token, work, a.type, a.title), indent=1))
            else:
                print(json.dumps(setup(a.url, a.token, work, a.title or "VIASafe potholes - Cameroon"), indent=1))
            return 0
        return subprocess.call([str(KIT_DIR / "labelstudio" / "labelstudio.sh"), a.action],
                               env={**__import__("os").environ, "POTHOLEDS_WORK": str(work)})
    return 2


def _can_cv2() -> bool:
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _scan_videos(work: Path) -> list[Path]:
    from .common.io import read_json

    out = []
    for m in (work / "scan").glob("*/meta.json"):
        p = (read_json(m, {}) or {}).get("source_path")
        if p and Path(p).exists():
            out.append(Path(p))
    return out


def rezone(work: Path, a) -> int:
    from .common.io import read_json, read_jsonl, write_json
    from .report.build import build
    from .scan.zones import clean_segments, find_zones

    zp = _zp(a)
    for zf in sorted((work / "scan").glob("*/zones.json")):
        d = read_json(zf, {})
        m = d.get("meta", {})
        if m.get("status") != "scanned" or (a.videos and m["video_id"] not in a.videos and m["video"] not in a.videos):
            continue
        samples = read_jsonl(zf.parent / "timeline.jsonl")
        zones = find_zones(samples, zp)
        clean = clean_segments(samples, zones, zp)
        m.update(zone_params=zp.to_dict(), zones=len(zones), zone_seconds=round(sum(z["duration_s"] for z in zones), 1),
                 clean_segments=len(clean), clean_seconds=round(sum(c["duration_s"] for c in clean), 1))
        try:
            from .common.video import Video
            from .scan.scanner import make_thumbs

            for old in (zf.parent / "thumbs").glob("*.jpg"):
                old.unlink()
            v = Video(m["source_path"])
            make_thumbs(v, samples, zones, zf.parent / "thumbs")
            v.close()
        except Exception as e:  # noqa: BLE001
            LOG.warning("%s: thumbnails not regenerated (%s)", m["video"], e)
        write_json(zf.parent / "meta.json", m)
        write_json(zf, {"meta": m, "zones": zones, "clean": clean})
        LOG.info("%s: %d zones", m["video"], len(zones))
    print(json.dumps(build(work / "scan"), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
