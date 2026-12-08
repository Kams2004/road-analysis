#!/usr/bin/env python3
"""Draws the sign templates of the synthetic classifier crops: templates/<code>__<variant>.png (RGBA, transparent
outside the sign, cut to the sign). Run on a developer machine when a sign is added (needs Pillow + DejaVu fonts);
the PNGs are part of the kit, the training container only reads them.

The drawings are the platform's own (mobile/scripts/gen-sign-icons.py - no third-party artwork), plus the few
signs drawn here: speed limits in a second typeface, end of a speed limit, bend chevrons.

    python3 scripts/render_templates.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from PIL import Image, ImageDraw

KIT = Path(__file__).resolve().parent.parent
GEN = KIT.parents[2] / "mobile" / "scripts" / "gen-sign-icons.py"
OUT = KIT / "templates"

spec = importlib.util.spec_from_file_location("gen_sign_icons", GEN)
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
K = g.K


def canvas():
    """The generator's canvas without its pale-blue disc: only the sign is drawn."""
    c = g.Canvas.__new__(g.Canvas)
    c.im = Image.new("RGBA", (256 * K, 256 * K), (0, 0, 0, 0))
    c.d = ImageDraw.Draw(c.im)
    return c


def save(c, name: str) -> None:
    im = c.im.resize((256, 256), Image.LANCZOS)
    box = im.getchannel("A").point(lambda a: 255 if a > 8 else 0).getbbox()
    im.crop(box).save(OUT / f"{name}.png", optimize=True)


# kit code -> drawing of the generator
FROM_GENERATOR = {
    "no_overtaking": "no_overtaking", "no_vehicles": "no_vehicles", "no_trucks": "no_trucks", "no_entry": "no_entry",
    "end_all_restrictions": "end_prohibition", "priority_road": "priority_road", "give_way": "give_way",
    "stop": "stop", "right_of_way_next_intersection": "crossroads", "general_caution": "general_danger",
    "curve_left": "curve_left", "curve_right": "curve_right", "double_curve": "double_bend",
    "hairpin_curve_left": "left_hairpin_curve", "bumpy_road": "uneven_road", "slippery_road": "slippery_road",
    "road_works": "road_works", "traffic_signals": "traffic_signals_ahead", "pedestrians": "pedestrians",
    "children_crossing": "children", "wild_animals": "animals", "turn_right_ahead": "turn_right_ahead",
    "turn_left_ahead": "turn_left_ahead", "ahead_only": "ahead_only", "keep_right": "keep_right",
    "keep_left": "keep_left", "roundabout": "roundabout_mandatory", "pedestrian_crossing": "pedestrian_crossing",
    # added with taxonomy 1.1.0
    "speed_bump": "speed_bump", "road_narrows": "narrow_road", "roundabout_ahead": "roundabout_ahead",
    "steep_descent": "steep_descent", "falling_rocks": "falling_rocks", "two_way_traffic": "two_way_traffic",
    "level_crossing": "level_crossing", "no_parking": "no_parking", "no_stopping": "no_stopping",
    "no_left_turn": "no_left_turn", "no_right_turn": "no_right_turn", "no_u_turn": "no_u_turn", "no_horn": "no_horn",
    "parking": "parking", "hospital": "hospital", "bus_stop": "bus_stop", "one_way": "one_way", "dead_end": "dead_end",
}
SPEEDS = (20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120)
END_SPEEDS = (30, 40, 50, 60, 70, 90)          # end_speed_limit_80 is its own (GTSRB) class


def speed(value: int, variant: int):
    c = canvas()
    if variant == 0:                            # the generator's own drawing
        g.SIGNS[f"speed_limit_{value}"](c)
        return c
    s = str(value)
    c.disc(128, 128, 94, g.WHITE)
    c.disc(128, 128, 91, g.RED)
    c.disc(128, 128, 66 if variant == 1 else 76, g.WHITE)       # a thick ring / a thin one
    size = (84 if variant == 1 else 92) if len(s) < 3 else (60 if variant == 1 else 68)
    c.text(s, 128, 131, size, g.BLACK, condensed=True)
    return c


def end_speed(value: int | None, variant: int):
    """End of a speed limit: grey number on white, crossed by a black diagonal band."""
    c = canvas()
    c.disc(128, 128, 94, g.WHITE)
    c.disc(128, 128, 91, g.BLACK if variant else g.GREY)
    c.disc(128, 128, 84, g.WHITE)
    if value is not None:
        s = str(value)
        c.text(s, 128, 131, 80 if len(s) < 3 else 60, g.GREY, condensed=len(s) > 2 or bool(variant))
    band = Image.new("RGBA", c.im.size, (0, 0, 0, 0))
    ImageDraw.Draw(band).line([(214 * K, 42 * K), (42 * K, 214 * K)], fill=g.BLACK, width=(14 if variant else 9) * K)
    mask = Image.new("L", c.im.size, 0)
    ImageDraw.Draw(mask).ellipse(c.box(128, 128, 84), fill=255)
    c.im.paste(band, (0, 0), Image.composite(band, Image.new("RGBA", c.im.size), mask).getchannel("A"))
    return c


def chevron(n: int, left: bool, colours):
    """Bend marker: n chevrons on a panel (blue / white, white / blue-green, red / white)."""
    bg, fg = colours
    c = canvas()
    w = 60 * n + 40
    x0 = 128 - w / 2
    c.rect(x0 - 4, 44, x0 + w + 4, 212, g.WHITE, r=8)
    c.rect(x0, 48, x0 + w, 208, bg, r=6)
    for i in range(n):
        cx = x0 + 20 + 60 * i + 30
        pts = [(cx + 22, 62), (cx - 10, 128), (cx + 22, 194), (cx - 6, 194), (cx - 38, 128), (cx - 6, 62)]
        c.poly(pts if left else [(2 * cx - x - 16, y) for x, y in pts], fg)
    return c


def speed_bump_blue(variant: int):
    """Speed bump shown as an indication: blue square, white triangle, black hump (the form used on Cameroon
    roads next to the red warning triangle; without it the classifier reads it as a pedestrian crossing)."""
    c = canvas()
    c.rect(34, 34, 222, 222, g.WHITE, r=12)
    c.rect(40, 40, 216, 216, g.BLUE, r=9)
    top, base = (64, 192) if variant == 0 else (72, 186)
    c.poly([(128, top), (202, base), (54, base)], g.WHITE)
    w, h = (40, 26) if variant == 0 else (34, 20)                 # half width / height of the hump
    c.d.chord([(128 - w) * K, (base - 8 - h) * K, (128 + w) * K, (base - 8 + h) * K], 180, 360, fill=g.BLACK)
    c.d.rectangle([(128 - w - 14) * K, (base - 10) * K, (128 + w + 14) * K, (base - 5) * K], fill=g.BLACK)
    return c


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.png"):
        old.unlink()
    n = 0
    for code, name in FROM_GENERATOR.items():
        c = canvas()
        g.SIGNS[name](c)
        save(c, f"{code}__a")
        n += 1
    for v in SPEEDS:
        for k in range(3):
            save(speed(v, k), f"speed_limit_{v}__{'abc'[k]}")
            n += 1
    for k, v in enumerate(END_SPEEDS):
        for variant in (0, 1):
            save(end_speed(v, variant), f"end_speed_limit__{v}{'ab'[variant]}")
            n += 1
    for variant in (0, 1):
        save(end_speed(80, variant), f"end_speed_limit_80__{'ab'[variant]}")
        n += 1
    for variant in (0, 1):
        save(speed_bump_blue(variant), f"speed_bump__{'bc'[variant]}")
        n += 1
    teal = (0, 150, 136, 255)
    for count in (1, 2, 3):
        for left in (True, False):
            for j, colours in enumerate(((g.BLUE, g.WHITE), (g.WHITE, teal), (g.WHITE, g.RED))):
                save(chevron(count, left, colours), f"chevron__{count}{'lr'[not left]}{'abc'[j]}")
                n += 1
    print(n, "templates ->", OUT)


if __name__ == "__main__":
    main()
