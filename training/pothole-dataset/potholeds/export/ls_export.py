"""`export`: Label Studio export (JSON or YOLO, folder or zip) -> group-split YOLO dataset.

Output layout (works as a `yolo_dirs` source of ai/training/pothole AND directly with ultralytics):
  <out>/{train,val,test}/{images,labels}/<stem>.jpg|txt    (class 0 = pothole, empty txt = background)
  <out>/data.yaml  manifest.csv  export_summary.json
"""
from __future__ import annotations


import json
import re
import shutil
import zipfile
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from ..common.io import read_csv, write_csv, write_json

from ..labels.convert import ls_to_yolo, parse_yolo_txt, yolo_line
from .split import SPLITS, assign_splits, group_key

LABEL = "pothole"


def stem_from_image_url(url: str) -> str:
    """'/data/local-files/?d=frames/X.jpg' | '/data/upload/1/ab12cd34-X.jpg' | 'X.jpg' -> 'X'."""
    u = urlparse(url or "")
    q = parse_qs(u.query)
    p = unquote(q["d"][0]) if "d" in q else unquote(u.path)
    return Path(p).stem


def _latest_annotation(task: dict) -> dict | None:
    anns = [a for a in task.get("annotations", []) or [] if not a.get("was_cancelled")]
    if not anns:
        return None
    return max(anns, key=lambda a: (str(a.get("updated_at") or a.get("created_at") or ""), a.get("id") or 0))


def _names(label) -> list[str]:
    return [label] if isinstance(label, str) else list(label)


def parse_ls_json(tasks: list[dict], label=LABEL) -> tuple[dict[str, dict], dict]:
    """-> ({stem: {"boxes": [(cx,cy,w,h)], "classes": [class index], "road_condition": str|None,
    "annotator": ...}}, stats). `label`: the class name, or the list of class names (index = YOLO id)."""
    names = _names(label)
    out, st = {}, {"tasks": len(tasks), "annotated": 0, "unannotated": 0, "boxes": 0, "other_labels": 0,
                    "rotated_skipped": 0, "rotated": 0}
    for t in tasks:
        data = t.get("data", {})
        stem = data.get("stem") or stem_from_image_url(data.get("image", ""))
        a = _latest_annotation(t)
        if a is None:
            st["unannotated"] += 1
            continue
        boxes, classes, cond = [], [], None
        for r in a.get("result", []):
            v = r.get("value", {})
            if r.get("type") == "rectanglelabels":
                hit = [n for n in v.get("rectanglelabels", []) if n in names]
                if not hit:
                    st["other_labels"] += 1
                    continue
                try:
                    b = ls_to_yolo(v, r.get("original_width") or 0, r.get("original_height") or 0)
                except ValueError:
                    st["rotated_skipped"] += 1
                    continue
                if abs(float(v.get("rotation", 0) or 0)) > 0.5:
                    st["rotated"] += 1
                if b[2] > 0 and b[3] > 0:
                    boxes.append(b)
                    classes.append(names.index(hit[0]))
            elif r.get("type") == "choices" and r.get("from_name") == "road_condition":
                cond = (v.get("choices") or [None])[0]
        st["annotated"] += 1
        st["boxes"] += len(boxes)
        out[stem] = {"boxes": boxes, "classes": classes, "road_condition": cond,
                     "annotator": (a.get("completed_by") if not isinstance(a.get("completed_by"), dict)
                                   else a["completed_by"].get("email"))}
    return out, st


def _match_stem(name: str, known: set[str]) -> str | None:
    s = Path(name).stem
    if s in known:
        return s
    # Label Studio prefixes uploaded / some exported files: '<8 hex>-<name>' or '<hash>__<name>'
    for cand in (re.sub(r"^[0-9a-f]{8}-", "", s), s.split("__", 1)[-1] if "__" in s else s):
        if cand in known:
            return cand
    hits = [k for k in known if s.endswith(k)]
    return max(hits, key=len) if hits else None


def parse_yolo_export(files: dict[str, bytes], known: set[str], label=LABEL) -> tuple[dict[str, dict], dict]:
    """files: {relative path: content} of a Label Studio YOLO export (labels/*.txt + classes.txt)."""
    names = _names(label)
    classes = []
    for k, v in files.items():
        if Path(k).name == "classes.txt":
            classes = [c.strip() for c in v.decode().splitlines() if c.strip()]
    if not classes:
        for k, v in files.items():
            if Path(k).name == "notes.json":
                classes = [c["name"] for c in sorted(json.loads(v)["categories"], key=lambda c: c["id"])]
    # Label Studio class id -> our class index (single class: the label, else id 0)
    if len(names) == 1:
        cmap = {classes.index(names[0]) if names[0] in classes else 0: 0}
    else:
        cmap = {i: names.index(c) for i, c in enumerate(classes) if c in names}
    out, st = {}, {"label_files": 0, "unmatched": [], "boxes": 0, "other_labels": 0}
    for k, v in files.items():
        if not k.endswith(".txt") or Path(k).name == "classes.txt" or "labels" not in Path(k).parts[:-1] and "/" in k:
            continue
        stem = _match_stem(k, known)
        if stem is None:
            st["unmatched"].append(k)
            continue
        boxes, cls = [], []
        for c, *b in parse_yolo_txt(v.decode()):
            if c in cmap:
                boxes.append(tuple(b))
                cls.append(cmap[c])
            else:
                st["other_labels"] += 1
        st["label_files"] += 1
        st["boxes"] += len(boxes)
        out[stem] = {"boxes": boxes, "classes": cls, "road_condition": None, "annotator": None}
    return out, st


def _read_tree(src: Path) -> dict[str, bytes]:
    if src.is_file() and zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as z:
            return {n: z.read(n) for n in z.namelist() if not n.endswith("/") and n.endswith((".txt", ".json"))}
    return {str(p.relative_to(src)): p.read_bytes() for p in src.rglob("*") if p.is_file()
            and p.suffix in (".txt", ".json")}


def load_export(src: Path, known: set[str], label=LABEL) -> tuple[dict[str, dict], dict]:
    src = Path(src)
    if src.is_file() and src.suffix == ".json":
        return parse_ls_json(json.loads(src.read_text()), label)
    files = _read_tree(src)
    js = [k for k in files if k.endswith(".json") and Path(k).name != "notes.json"]
    if js and not any(k.endswith(".txt") and Path(k).name != "classes.txt" for k in files):
        return parse_ls_json(json.loads(files[js[0]]), label)
    return parse_yolo_export(files, known, label)


def known_frames(work: Path, det_type: str = LABEL) -> dict[str, dict]:
    """Frames an export may contain: the kit's video frames (pothole only, work/frames/frames.csv) + the
    platform frames pulled by `platform-pull` (work/platform/<type>/frames.csv, `path` relative to work)."""
    kit, plat = work / "frames" / "frames.csv", work / "platform" / det_type / "frames.csv"
    server = work / "server_ls" / det_type / "frames.csv"         # `server-ls-pull`: the platform's Label Studio
    frames = {r["stem"]: r for r in read_csv(kit)} if det_type == LABEL and kit.exists() else {}
    for f in (plat, server):
        if f.exists():
            for r in read_csv(f):
                frames[r["stem"]] = r
    return frames


def _image_path(work: Path, row: dict) -> Path:
    return work / row["path"] if row.get("path") else work / "frames" / row["file"]


def run(work: Path, src: Path, out: Path, *, by: str = "zone", seed: int = 42, ratios: dict | None = None,
        link: bool = False, det_type: str = LABEL, classes: list[str] | None = None) -> dict:
    classes = classes or [LABEL]
    frames = known_frames(work, det_type)
    srcs = [Path(p) for p in src] if isinstance(src, (list, tuple)) else [Path(src)]
    labels, st = {}, {}
    for one in srcs:                    # several Label Studio projects (kit frames + platform review) -> one dataset
        lab, s1 = load_export(one, set(frames), classes)
        labels.update(lab)
        st = s1 if len(srcs) == 1 else {**st, str(one): s1}
    missing = sorted(s for s in labels if s not in frames)
    labels = {s: v for s, v in labels.items() if s in frames}
    if not labels:
        raise SystemExit(f"no annotated frame of {work / 'frames'} found in {src} ({st})")
    split = assign_splits([(s, len(v["boxes"]), max(v.get("classes") or [0 if v["boxes"] else -1]))
                           for s, v in labels.items()], ratios, seed, by)
    if out.exists():
        shutil.rmtree(out)
    for s in SPLITS:
        (out / s / "images").mkdir(parents=True, exist_ok=True)
        (out / s / "labels").mkdir(parents=True, exist_ok=True)
    rows = []
    for stem, v in sorted(labels.items()):
        sp, fr = split[stem], frames[stem]
        dst = out / sp / "images" / f"{stem}.jpg"
        srcimg = _image_path(work, fr)
        if link:
            try:
                dst.hardlink_to(srcimg)
            except OSError:
                shutil.copy2(srcimg, dst)
        else:
            shutil.copy2(srcimg, dst)
        cls = v.get("classes") or [0] * len(v["boxes"])
        (out / sp / "labels" / f"{stem}.txt").write_text("".join(yolo_line(c, b) + "\n" for c, b in zip(cls, v["boxes"])))
        rows.append({"stem": stem, "split": sp, "group": group_key(stem, by), "n_boxes": len(v["boxes"]),
                     "road_condition": v.get("road_condition") or "", "kind": fr.get("kind", ""), "video": fr["video"],
                     "t": fr["t"], "lat": fr.get("lat"), "lon": fr.get("lon"), "annotator": v.get("annotator") or ""})
    write_csv(out / "manifest.csv", rows)
    names = "".join(f"  {i}: {c}\n" for i, c in enumerate(classes))
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
                                   f"names:\n{names}nc: {len(classes)}\n")
    summ = {"source": [str(p) for p in srcs] if len(srcs) > 1 else str(srcs[0]), "parse": st, "not_in_frames": missing[:20], "n_not_in_frames": len(missing),
            "split_by": by, "images": len(rows), "groups": len({r["group"] for r in rows}),
            "per_split": {s: {"images": sum(1 for r in rows if r["split"] == s),
                              "positive": sum(1 for r in rows if r["split"] == s and r["n_boxes"]),
                              "boxes": sum(r["n_boxes"] for r in rows if r["split"] == s),
                              "groups": len({r["group"] for r in rows if r["split"] == s})} for s in SPLITS}}
    write_json(out / "export_summary.json", summ)
    return summ


def from_prelabel(work: Path, out: Path, **kw) -> dict:
    """Unreviewed shortcut (debug / smoke only): treat the prelabel predictions as annotations."""
    tasks = json.loads((work / "prelabel" / "labelstudio_tasks.json").read_text())
    for t in tasks:
        t["annotations"] = [{"id": 1, "result": (t.get("predictions") or [{}])[0].get("result", [])}]
    tmp = work / "prelabel" / "_as_annotations.json"
    tmp.write_text(json.dumps(tasks))
    return run(work, tmp, out, **kw)


def group_regex() -> str:
    """Regex for ai/training/pothole `group_regex`: first match group = leakage group (video + zone)."""
    return r"^(.+?__[zn]\d+)__t\d+"



