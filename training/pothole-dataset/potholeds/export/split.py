"""Leakage-safe train/val/test split: every frame of a group (video + zone, or whole video) goes to the
same split. Greedy fill by group size, stratified by groups with / without boxes (pure)."""
from __future__ import annotations

import random
from collections import defaultdict

from ..common.paths import parse_stem

SPLITS = ("train", "val", "test")


def group_key(stem: str, by: str = "zone") -> str:
    """'zone' -> '<video>__z003' / '<video>__n001'; 'video' -> '<video>'; unknown names -> the stem itself."""
    d = parse_stem(stem)
    if not d:
        return stem
    return d["video"] if by == "video" else d["group"]


def assign_splits(items: list[tuple], ratios: dict | None = None, seed: int = 42,
                  by: str = "zone") -> dict[str, str]:
    """items: [(stem, n_boxes)] or [(stem, n_boxes, rarest_class)] -> {stem: split}.

    Groups are filled per stratum: with the third value (the rarest class id in the frame, -1 = none),
    a group's stratum is its rarest class, so a rare class (e.g. degraded_road) gets the same ratios as
    the others; without it, groups with / without boxes."""
    ratios = ratios or {"train": 0.7, "val": 0.15, "test": 0.15}
    groups: dict[str, list[tuple[str, int]]] = defaultdict(list)
    rare: dict[str, int] = defaultdict(lambda: -1)
    cls_of: dict[str, int] = {}
    for it in items:
        stem, n = it[0], it[1]
        g = group_key(stem, by)
        groups[g].append((stem, n))
        cls = it[2] if len(it) > 2 else (0 if n > 0 else -1)
        cls_of[stem] = cls
        rare[g] = max(rare[g], cls)
    # a group weighs its frames showing the stratum's class (a zone of 40 frames with 3 degraded ones
    # weighs 3 for the degraded stratum), so the rare class itself gets the ratios
    weight = {g: (sum(1 for stem, _ in v if cls_of[stem] == rare[g]) or len(v)) if rare[g] > 0 else len(v)
              for g, v in groups.items()}
    rng = random.Random(seed)
    strata = sorted({rare[g] for g in groups}, reverse=True)
    out: dict[str, str] = {}
    for st in strata:
        glist = sorted(g for g in groups if rare[g] == st)
        rng.shuffle(glist)
        # biggest groups first so they do not unbalance the end of the fill
        glist.sort(key=lambda g: -weight[g])
        total = sum(weight[g] for g in glist) or 1
        fill = dict.fromkeys(SPLITS, 0)
        for g in glist:
            s = min(SPLITS, key=lambda k: (fill[k] / total - ratios.get(k, 0.0), SPLITS.index(k)))
            for stem, _ in groups[g]:
                out[stem] = s
            fill[s] += weight[g]
    return out
