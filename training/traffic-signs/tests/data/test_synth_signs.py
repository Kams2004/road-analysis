"""Synthetic crops: every taxonomy code with a drawing, crops of the size of real ones, deterministic."""
import random
from pathlib import Path

from PIL import Image

from signs.common import PROJECT_DIR
from signs.data import synth_signs as sy
from signs.data.taxonomy import load_taxonomy


def test_templates_match_the_taxonomy():
    tpl = sy.templates_by_code(PROJECT_DIR / "templates")
    tax = load_taxonomy(p=PROJECT_DIR / "taxonomy.yaml")
    assert not set(tpl) - set(tax.signs)                         # no drawing without a code
    for code in ("speed_limit_90", "speed_limit_110", "speed_bump", "pedestrian_crossing", "chevron", "parking"):
        assert tpl.get(code), code
    drawn_or_public = set(tpl) | set(tax.gtsrb.values())
    assert set(tax.signs) - drawn_or_public == {"not_a_sign", "speed_limit_unknown", "traffic_light", "unknown_sign"}


def test_render_and_degrade_sizes():
    tpl = Image.open(sy.templates_by_code(PROJECT_DIR / "templates")["speed_limit_90"][0]).convert("RGBA")
    bg = Image.new("RGB", (704, 576), (90, 120, 90))
    rng = random.Random(3)
    for _ in range(30):
        c = sy.render(tpl, bg if rng.random() < 0.5 else None, rng)
        assert c.mode == "RGB" and 6 <= min(c.size) and max(c.size) <= sy.SIZE_RANGE[1] * 2
    big = Image.new("RGB", (200, 200), (200, 30, 30))
    d = sy.degrade(big, random.Random(1))
    assert max(d.size) <= sy.SIZE_RANGE[1] * 1.3 + 1


def test_generate_is_resumable_and_deterministic(tmp_path: Path):
    tpl = sy.templates_by_code(PROJECT_DIR / "templates")
    recs = sy.generate(tpl, ["speed_limit_90", "stop", "no_such_code"], tmp_path, {"train": 3, "val": 1}, {}, seed=1)
    assert len(recs) == 8 and {r["code"] for r in recs} == {"speed_limit_90", "stop"}
    assert all(Path(r["src"]).exists() and r["kind"] == "synthetic" and r["box"] is None for r in recs)
    first = Path(recs[0]["src"]).read_bytes()
    again = sy.generate(tpl, ["speed_limit_90", "stop"], tmp_path, {"train": 3, "val": 1}, {}, seed=1)
    assert [r["uid"] for r in again] == [r["uid"] for r in recs] and Path(again[0]["src"]).read_bytes() == first
