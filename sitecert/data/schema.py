"""Cohort schema: one ``SiteData`` per acquisition site, grouped into a ``Cohort``."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

# Primary task (MICCAI paper): cervical biopsy grading, ordinal, two-tier SIL terminology.
# TissueNet (benign / low / high malignant potential / invasive), the Glasgow cohort
# (normal / low-grade / high-grade / malignant) and IMP (non-neoplastic / LSIL / HSIL) map onto it.
CERVICAL_GRADE_CLASSES = ("normal", "LSIL", "HSIL", "cancer")
# Cross-cancer extension (journal paper).
ORAL_LESION_CLASSES = ("normal", "dysplasia", "OSCC")
ENDOMETRIAL_CLASSES = ("benign", "hyperplasia", "malignant")   # provisional; confirm vs Glasgow labels


@dataclass
class SiteData:
    """Cases from one acquisition site.

    Attributes
    ----------
    name: site identifier, e.g. ``"GBR-A"``.
    X: (n, d) feature embeddings, one row per case (slide- or patient-level).
    y: (n,) integer labels in ``0..K-1``.
    meta: acquisition descriptors (country, scanner, stain protocol, magnification, ...).
    """

    name: str
    X: np.ndarray
    y: np.ndarray
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=float)
        self.y = np.asarray(self.y, dtype=int)
        if self.X.ndim != 2:
            raise ValueError(f"{self.name}: X must be 2-D, got shape {self.X.shape}")
        if len(self.X) != len(self.y):
            raise ValueError(f"{self.name}: X has {len(self.X)} rows but y has {len(self.y)}")

    @property
    def n(self) -> int:
        return len(self.y)

    def prevalence(self, n_classes: int) -> np.ndarray:
        return np.bincount(self.y, minlength=n_classes) / max(self.n, 1)

    def split(self, frac: float, rng: np.random.Generator, stratify: bool = True
              ) -> tuple["SiteData", "SiteData"]:
        """Random (optionally stratified) split into two disjoint ``SiteData`` objects."""
        idx = rng.permutation(self.n)
        if stratify:
            first = np.zeros(self.n, dtype=bool)
            for k in np.unique(self.y):
                members = idx[self.y[idx] == k]
                first[members[: int(round(frac * len(members)))]] = True
            a, b = np.flatnonzero(first), np.flatnonzero(~first)
        else:
            cut = int(round(frac * self.n))
            a, b = idx[:cut], idx[cut:]
        return self.subset(a, "a"), self.subset(b, "b")

    def subset(self, idx: np.ndarray, tag: str = "") -> "SiteData":
        name = f"{self.name}:{tag}" if tag else self.name
        return SiteData(name, self.X[idx], self.y[idx], dict(self.meta))


@dataclass
class Cohort:
    """A multi-site cohort with a shared label space."""

    sites: dict[str, SiteData]
    class_names: tuple[str, ...] = CERVICAL_GRADE_CLASSES

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    def __getitem__(self, name: str) -> SiteData:
        return self.sites[name]

    def __iter__(self) -> Iterator[SiteData]:
        return iter(self.sites.values())

    def names(self) -> list[str]:
        return list(self.sites)

    def pooled(self, names: list[str]) -> SiteData:
        """Concatenate several sites into one pseudo-site (e.g. a multi-site source)."""
        parts = [self.sites[n] for n in names]
        return SiteData("+".join(names), np.vstack([p.X for p in parts]),
                        np.concatenate([p.y for p in parts]), {"pooled_from": names})

    def summary(self) -> list[dict]:
        rows = []
        for s in self:
            row = {"site": s.name, "n": s.n}
            row.update({f"prev[{c}]": round(float(p), 3)
                        for c, p in zip(self.class_names, s.prevalence(self.n_classes))})
            row.update({k: v for k, v in s.meta.items() if isinstance(v, (str, int, float))})
            rows.append(row)
        return rows
