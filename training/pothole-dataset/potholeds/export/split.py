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


def assign_splits(items: list[tuple[str, int]], ratios: dict | None = None, seed: int = 42,
                  by: str = "zone") -> dict[str, str]:
    """items: [(stem, n_boxes)] -> {stem: split}."""
    ratios = ratios or {"train": 0.7, "val": 0.15, "test": 0.15}
    groups: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for stem, n in items:
        groups[group_key(stem, by)].append((stem, n))
    rng = random.Random(seed)
    pos = sorted(g for g, v in groups.items() if any(n > 0 for _, n in v))
    neg = sorted(g for g, v in groups.items() if not any(n > 0 for _, n in v))
    out: dict[str, str] = {}
    for glist in (pos, neg):
        rng.shuffle(glist)
        # biggest groups first so they do not unbalance the end of the fill
        glist.sort(key=lambda g: -len(groups[g]))
        total = sum(len(groups[g]) for g in glist) or 1
        fill = dict.fromkeys(SPLITS, 0)
        for g in glist:
            s = min(SPLITS, key=lambda k: (fill[k] / total - ratios.get(k, 0.0), SPLITS.index(k)))
            for stem, _ in groups[g]:
                out[stem] = s
            fill[s] += len(groups[g])
    return out
