"""taxonomy.yaml loader + validation (sign codes, families, source mappings)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

from ..common import PROJECT_DIR

GTSRB_NUM_CLASSES = 43


class Taxonomy:
    def __init__(self, data: dict, source: Path | None = None):
        self.data = data
        self.source = source
        self.version = str(data.get("version", "0"))
        self.families: dict = data.get("families", {})
        self.signs: dict = data.get("signs", {})
        self.detector_classes: list[str] = list(data.get("detector_classes", ["traffic_sign", "traffic_light"]))
        self.special: dict = data.get("special", {})
        m = data.get("mappings", {}) or {}
        self.gtsrb: dict[int, str] = {int(k): v for k, v in (m.get("gtsrb") or {}).items()}
        self.dfg: dict[str, str] = {str(k): v for k, v in (m.get("dfg") or {}).items()}
        self.local: dict[str, str | None] = dict(m.get("local") or {})
        self.oi_detector: dict[str, str] = dict(m.get("openimages_detector") or {})
        self.oi_classifier: dict[str, str] = dict(m.get("openimages_classifier") or {})

    @property
    def unknown(self) -> str:
        return self.special.get("unknown", "unknown_sign")

    @property
    def reject(self) -> str:
        return self.special.get("reject", "not_a_sign")

    @property
    def light(self) -> str:
        return self.special.get("traffic_light", "traffic_light")

    def name(self, code: str, lang: str = "en") -> str:
        return (self.signs.get(code) or {}).get(lang, code)

    def family(self, code: str) -> str:
        return (self.signs.get(code) or {}).get("family", "other")

    def labels(self, codes: list[str]) -> dict:
        """{code: {fr, en, family}} for the classifier card."""
        return {c: {"fr": self.name(c, "fr"), "en": self.name(c, "en"), "family": self.family(c)} for c in codes}

    def sha256(self) -> str:
        if self.source and self.source.exists():
            return hashlib.sha256(self.source.read_bytes()).hexdigest()
        return hashlib.sha256(yaml.safe_dump(self.data, sort_keys=True).encode()).hexdigest()

    def validate(self) -> list[str]:
        """Return a list of problems (empty = valid)."""
        errs = []
        for code, s in self.signs.items():
            for k in ("fr", "en", "family"):
                if not (s or {}).get(k):
                    errs.append(f"sign {code}: missing {k}")
            if (s or {}).get("family") not in self.families:
                errs.append(f"sign {code}: unknown family {(s or {}).get('family')!r}")
        missing = sorted(set(range(GTSRB_NUM_CLASSES)) - set(self.gtsrb))
        if missing:
            errs.append(f"GTSRB class ids without mapping: {missing}")
        for src, mp in (("gtsrb", self.gtsrb), ("dfg", self.dfg), ("local", self.local),
                        ("openimages_classifier", self.oi_classifier)):
            for k, v in mp.items():
                if v is not None and v not in self.signs:
                    errs.append(f"mappings.{src}[{k}] -> unknown code {v!r}")
        for k, v in self.oi_detector.items():
            if v not in self.detector_classes:
                errs.append(f"mappings.openimages_detector[{k}] -> {v!r} is not a detector class")
        for role in ("unknown", "reject", "traffic_light"):
            if self.special.get(role) and self.special[role] not in self.signs:
                errs.append(f"special.{role} -> unknown code {self.special[role]!r}")
        return errs


def load_taxonomy(cfg: dict | None = None, p: str | Path | None = None) -> Taxonomy:
    if p is None:
        p = (cfg or {}).get("taxonomy", "taxonomy.yaml")
    p = Path(p)
    if not p.is_absolute():
        p = PROJECT_DIR / p
    with open(p, encoding="utf-8") as f:
        t = Taxonomy(yaml.safe_load(f) or {}, p)
    errs = t.validate()
    if errs:
        raise ValueError("invalid taxonomy.yaml:\n  " + "\n  ".join(errs))
    return t
