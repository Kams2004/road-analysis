"""Synthetic classifier crops: the kit's own sign drawings (templates/<code>__<variant>.png, drawn by
scripts/render_templates.py) pasted on pieces of real dashcam frames and degraded until they look like what
the detector cuts out of our videos - a sign of 14 to 60 pixels, faded, tilted, blurred by the vehicle's speed
and by the video compression, in a box that does not fit it exactly.

Why: the public sign set (GTSRB) is German and sharp. It has no 90 / 110, no speed-bump or pedestrian-crossing
sign, and a classifier trained on it alone calls our small blurred 50 and 60 "unknown". The few real crops the
validators named (tens per class) are not enough to learn from, but every class can be drawn.

    templates_by_code(dir)                 {code: [template paths]}
    render(template, background, rng)      one crop (PIL RGB), cut like the API (sign + padding)
    degrade(crop, rng)                     the same camera degradation applied to a real, sharp crop (GTSRB)
"""
from __future__ import annotations

import io
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

SIZE_RANGE = (13, 64)        # longer side of the sign in the crop, pixels (validated signs: 14 … 45)
WORK = 4                     # the sign is composed at WORK × its final size, then shrunk


def templates_by_code(root: Path) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(root.glob("*.png")) if root.is_dir() else []:
        out[p.stem.split("__")[0]].append(p)
    return dict(out)


def _log_uniform(rng: random.Random, lo: float, hi: float) -> float:
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def _age(tpl: Image.Image, rng: random.Random) -> Image.Image:
    """Sun-faded paint, dirt, a colour cast, a dark or backlit sign."""
    a = tpl.getchannel("A")
    rgb = tpl.convert("RGB")
    rgb = ImageEnhance.Color(rgb).enhance(rng.uniform(0.25, 1.1))
    rgb = ImageEnhance.Contrast(rgb).enhance(rng.uniform(0.55, 1.1))
    gain = rng.uniform(0.3, 0.55) if rng.random() < 0.15 else rng.uniform(0.6, 1.2)
    arr = np.asarray(rgb, np.float32) * gain * np.array([rng.uniform(0.88, 1.1) for _ in range(3)], np.float32)
    fade = rng.uniform(0.0, 0.45) if rng.random() < 0.6 else 0.0
    arr = arr * (1 - fade) + rng.uniform(150, 235) * fade
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    out.putalpha(a)
    return out


def _warp(tpl: Image.Image, rng: random.Random, squash: float) -> Image.Image:
    """Seen from the side (narrower), slightly rotated; `squash` < 1 flattens it (half-height video frames)."""
    w, h = tpl.size
    tpl = tpl.resize((max(4, round(w * rng.uniform(0.6, 1.0))), max(4, round(h * squash * rng.uniform(0.9, 1.0)))),
                     Image.BICUBIC)
    w, h = tpl.size
    d = rng.uniform(0.0, 0.12) * h
    left = rng.random() < 0.5                          # the far side is shorter
    quad = (0, d if left else 0, 0, h - (d if left else 0), w, h - (0 if left else d), w, 0 if left else d)
    tpl = tpl.transform((w, h), Image.QUAD, quad, Image.BICUBIC)
    return tpl.rotate(rng.uniform(-9, 9), Image.BICUBIC, expand=True)


def _background(bg: Image.Image | None, size: tuple[int, int], rng: random.Random) -> Image.Image:
    w, h = size
    if bg is not None and bg.width > 40 and bg.height > 40:
        k = rng.uniform(0.6, 1.6)                      # the piece of the frame the box would cover
        cw, ch = max(8, min(bg.width, round(w / WORK * k))), max(8, min(bg.height, round(h / WORK * k)))
        x, y = rng.randint(0, bg.width - cw), rng.randint(0, max(0, int(bg.height * 0.8) - ch))
        return bg.crop((x, y, x + cw, y + ch)).resize((w, h), Image.BICUBIC)
    base = np.array([rng.uniform(40, 200) for _ in range(3)], np.float32)
    noise = np.random.RandomState(rng.randrange(1 << 30)).normal(0, 18, (max(2, h // 16), max(2, w // 16), 3))
    small = Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8))
    return small.resize((w, h), Image.BICUBIC)


def camera(im: Image.Image, rng: random.Random, strength: float = 1.0) -> Image.Image:
    """What the dashcam and its video compression do to a small object: blur, noise, JPEG blocks."""
    r = rng.uniform(0.0, 0.9) * strength
    if r > 0.05:
        im = im.filter(ImageFilter.GaussianBlur(r))
    if rng.random() < 0.35 * strength:                 # motion: a short horizontal or vertical smear
        n = rng.choice((2, 3))
        k = [1 / n] * n
        kern = ImageFilter.Kernel((3, 3), ([0, 0, 0] + (k + [0] * 3)[:3] + [0, 0, 0]) if rng.random() < 0.6 else
                                  [0, (k + [0] * 3)[0], 0, 0, (k + [0] * 3)[1], 0, 0, (k + [0] * 3)[2], 0], scale=1)
        im = im.filter(kern)
    arr = np.asarray(im, np.float32)
    arr = arr + np.random.RandomState(rng.randrange(1 << 30)).normal(0, rng.uniform(1.0, 6.0) * strength, arr.shape)
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=int(rng.uniform(22, 80)))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def render(tpl: Image.Image, bg: Image.Image | None, rng: random.Random) -> Image.Image:
    """One synthetic crop: sign of SIZE_RANGE pixels in a padded, slightly off-centre box."""
    size = _log_uniform(rng, *SIZE_RANGE)
    squash = 0.5 if size >= 22 and rng.random() < 0.15 else 1.0    # 720×288 recordings: objects half as high
    soften = min(1.0, max(0.4, size / 30.0))           # a 14-pixel sign cannot take the blur a 40-pixel one can
    sign = _warp(_age(tpl, rng), rng, squash)
    k = size * WORK / max(sign.size)
    sign = sign.resize((max(4, round(sign.width * k)), max(4, round(sign.height * k))), Image.LANCZOS)
    pads = [rng.uniform(0.04, 0.38) for _ in range(4)]             # left, top, right, bottom: the box never fits
    W = round(sign.width * (1 + pads[0] + pads[2]))
    H = round(sign.height * (1 + pads[1] + pads[3]))
    canvas = _background(bg, (W, H), rng)
    x, y = round(sign.width * pads[0]), round(sign.height * pads[1])
    if rng.random() < 0.5:                                          # its post
        d = ImageDraw.Draw(canvas)
        pw = max(1, round(sign.width * rng.uniform(0.05, 0.1)))
        g = int(rng.uniform(60, 170))
        d.rectangle((x + sign.width // 2 - pw // 2, y + sign.height - 2, x + sign.width // 2 + pw // 2, H), fill=(g, g, g))
    soft = sign.getchannel("A").filter(ImageFilter.GaussianBlur(WORK * 0.35))
    canvas.paste(sign.convert("RGB"), (x, y), soft)
    if rng.random() < 0.08:                                         # a branch, a pole in front of it
        d = ImageDraw.Draw(canvas)
        g = (int(rng.uniform(20, 90)), int(rng.uniform(40, 110)), int(rng.uniform(20, 80)))
        x0 = rng.randint(0, W)
        d.line((x0, 0, x0 + rng.randint(-W // 3, W // 3), H), fill=g, width=max(1, round(W * rng.uniform(0.04, 0.12))))
    canvas = canvas.filter(ImageFilter.GaussianBlur(WORK * rng.uniform(0.2, 0.7) * soften))
    out = canvas.resize((max(6, round(W / WORK)), max(6, round(H / WORK))), Image.BOX)
    return camera(out, rng, soften)


def degrade(crop: Image.Image, rng: random.Random) -> Image.Image:
    """A sharp real crop (GTSRB) seen as our cameras see signs: shrunk to SIZE_RANGE, blurred, compressed."""
    size = _log_uniform(rng, *SIZE_RANGE) * 1.3                    # the crop includes its padding
    k = size / max(crop.size)
    if k < 1:
        crop = crop.resize((max(6, round(crop.width * k)), max(6, round(crop.height * k))), Image.BOX)
    if rng.random() < 0.15:
        crop = crop.resize((crop.width, max(4, crop.height // 2)), Image.BOX)
    crop = ImageEnhance.Color(crop).enhance(rng.uniform(0.4, 1.1))
    return camera(crop, rng)


def generate(templates: dict[str, list[Path]], codes: list[str], out_dir: Path, per_split: dict[str, int],
             backgrounds: dict[str, list[str]], seed: int = 0) -> list[dict]:
    """<out_dir>/<split>/<code>/syn_<n>.jpg for every code that has a template. Returns classifier records."""
    recs = []
    cache: dict[str, Image.Image] = {}
    for split, n in per_split.items():
        bgs = backgrounds.get(split) or backgrounds.get("train") or []
        for code in codes:
            tpls = templates.get(code)
            if not tpls or n <= 0:
                continue
            rng = random.Random(f"{seed}:{split}:{code}")
            d = out_dir / split / code
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                dst = d / f"syn_{i:05d}.jpg"
                if not dst.exists():
                    tp = tpls[i % len(tpls)]
                    if str(tp) not in cache:
                        cache[str(tp)] = Image.open(tp).convert("RGBA")
                    bg = None
                    if bgs:
                        try:
                            with Image.open(rng.choice(bgs)) as b:
                                bg = b.convert("RGB")
                        except Exception:  # noqa: BLE001
                            bg = None
                    render(cache[str(tp)], bg, rng).save(dst, quality=92)
                recs.append({"split": split, "code": code, "kind": "synthetic", "category": "drawn",
                             "src": str(dst), "box": None, "uid": f"syn_{split}_{code}_{i:05d}", "source": "synthetic"})
    return recs
