"""Semi-synthetic multi-site benchmarks with controllable shift mechanisms.

The generator follows the causal taxonomy of dataset shift in medical imaging
(Castro et al., 2020): each target site differs from the source through any combination of

* **prevalence shift**  -- p_t(y) != p_s(y), with p(x | y) unchanged (pure label shift), e.g. a
  colposcopy referral clinic enriched for high-grade lesions versus a screening population;
* **acquisition shift** -- stain protocol, scanner and scan magnification act on the latent tissue
  representation z through a hospital-specific affine map x = M_h z + b_h plus sensor noise, so
  p_t(x | y) != p_s(x | y);
* **annotation shift**  -- site-specific inter-observer variability: with probability rho_s a
  case's recorded grade moves to an adjacent category, the dominant disagreement pattern for
  LSIL/HSIL (cervical) and dysplasia (oral) grading.

Two benchmarks are provided:

* ``default_benchmark``: the primary cervical grading task (normal / LSIL / HSIL / cancer) at six
  sites mirroring the UK, French, Portuguese and US public cohorts;
* ``cross_cancer_benchmark``: several cancers (cervical, oral, endometrial) imaged at the *same*
  hospitals. The acquisition map is drawn per hospital, so it is shared across organs, plus a
  small organ-specific component. This is the generative assumption behind hypothesis H5
  (site certification transfers across cancer types), and ``organ_shift`` controls how far it
  is violated.

Features stand in for slide-level embeddings from a frozen extractor. Ordinal class means lie
along a shared direction so that adjacent grades overlap more than distant ones. Every
quantity is seeded, so the benchmark is bit-for-bit reproducible on a laptop CPU.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from sitecert.data.schema import (CERVICAL_GRADE_CLASSES, ENDOMETRIAL_CLASSES,
                                  ORAL_LESION_CLASSES, Cohort, SiteData)

ACQUISITION_SEED = 7_000_001   # hospital acquisition maps do not depend on the cancer/task seed


@dataclass
class SiteSpec:
    name: str
    n: int
    prevalence: tuple[float, ...]
    country: str = "NA"
    scanner: str = "Scanner-A"
    stain_protocol: str = "Protocol-A"
    magnification: int = 40       # scan magnification
    stain_shift: float = 0.0      # strength of the hospital-specific linear colour/texture map
    scanner_shift: float = 0.0    # norm of the additive scanner offset
    sensor_noise: float = 0.0     # extra isotropic noise (focus, compression)
    label_noise: float = 0.0      # probability of an adjacent-grade annotation change
    hospital: str = ""            # sites sharing a hospital share the acquisition map
    organ_shift: float = 0.0      # organ-specific deviation from the hospital acquisition map
    role: str = "target"
    notes: str = ""


@dataclass
class BenchmarkSpec:
    sites: list[SiteSpec]
    dim: int = 32
    class_sep: float = 1.6
    seed: int = 20261207
    class_names: tuple[str, ...] = CERVICAL_GRADE_CLASSES
    reference_magnification: int = 40
    task: str = "cervical"
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def default_benchmark(seed: int = 20261207) -> BenchmarkSpec:
    """Primary cervical grading benchmark. Country codes mirror the public cohorts audited in
    ``docs/datasets.md`` (UK, France, Portugal, USA); site descriptors are generic labels, not
    claims about real centres. Prevalence order: (normal, LSIL, HSIL, cancer)."""
    S = SiteSpec
    return BenchmarkSpec(seed=seed, sites=[
        S("SRC-GBR", 3000, (0.40, 0.25, 0.25, 0.10), "GBR", role="source",
          notes="reference hospital used for model training and source calibration"),
        S("GBR-B", 4000, (0.20, 0.20, 0.40, 0.20), "GBR",
          notes="prevalence shift only (colposcopy referral case mix, same laboratory and scanner)"),
        S("FRA-A", 4000, (0.40, 0.25, 0.25, 0.10), "FRA", scanner="Scanner-B",
          stain_protocol="Protocol-B", magnification=20, stain_shift=0.35, scanner_shift=0.6,
          notes="acquisition shift only (different scanner vendor and staining, 20x)"),
        S("FRA-B", 4000, (0.50, 0.25, 0.18, 0.07), "FRA", stain_shift=0.10, label_noise=0.18,
          notes="annotation shift (LSIL/HSIL boundary disagreement) with a screening case mix"),
        S("PRT-A", 4000, (0.25, 0.20, 0.45, 0.10), "PRT", scanner="Scanner-C",
          stain_protocol="Protocol-C", stain_shift=0.45, scanner_shift=0.9, sensor_noise=0.25,
          notes="prevalence + acquisition shift (excision specimens enriched for HSIL)"),
        S("USA-A", 4000, (0.10, 0.10, 0.20, 0.60), "USA", scanner="Scanner-D",
          stain_protocol="Protocol-D", magnification=20, stain_shift=0.70, scanner_shift=1.3,
          sensor_noise=0.40, label_noise=0.10, notes="severe mixed shift (carcinoma-dominated)"),
    ])


HOSPITALS = (   # name, stain_shift, scanner_shift, sensor_noise, magnification
    ("H-SRC", 0.00, 0.0, 0.00, 40),
    ("H-1", 0.20, 0.3, 0.00, 40),
    ("H-2", 0.30, 0.5, 0.05, 40),
    ("H-3", 0.45, 0.8, 0.15, 20),
    ("H-4", 0.55, 0.6, 0.25, 40),
    ("H-5", 0.70, 1.2, 0.35, 20),
)
CANCERS = {"cervical": CERVICAL_GRADE_CLASSES, "oral": ORAL_LESION_CLASSES,
           "endometrial": ENDOMETRIAL_CLASSES}


def cross_cancer_benchmark(seed: int = 20261207, n: int = 2000, organ_shift: float = 0.15,
                           cancers: tuple[str, ...] = ("cervical", "oral", "endometrial")
                           ) -> dict[str, BenchmarkSpec]:
    """The same six hospitals image several cancers. Site names equal hospital names in every
    cancer's cohort, so per-hospital quantities can be compared across cancers. Case mix is
    drawn per (hospital, cancer), so prevalence shift is not shared across organs."""
    specs = {}
    for ci, cancer in enumerate(cancers):
        classes = CANCERS[cancer]
        prng = np.random.default_rng([seed, 101 + ci])
        sites = []
        for h, stain, scan, noise, mag in HOSPITALS:
            prev = tuple(prng.dirichlet(np.full(len(classes), 4.0)).round(4))
            prev = prev[:-1] + (round(1.0 - sum(prev[:-1]), 4),)
            sites.append(SiteSpec(h, n, prev, stain_shift=stain, scanner_shift=scan,
                                  sensor_noise=noise, magnification=mag, hospital=h,
                                  organ_shift=0.0 if h == "H-SRC" else organ_shift,
                                  role="source" if h == "H-SRC" else "target",
                                  notes=f"{cancer} at {h}"))
        specs[cancer] = BenchmarkSpec(sites=sites, seed=seed + 1000 * (ci + 1),
                                      class_names=classes, task=cancer)
    return specs


def _acquisition(s: SiteSpec, spec: BenchmarkSpec, srng: np.random.Generator):
    d = spec.dim
    arng = (np.random.default_rng([ACQUISITION_SEED, _stable_hash(s.hospital)]) if s.hospital
            else srng)
    q = arng.normal(size=(d, d)) / np.sqrt(d)
    b_dir = arng.normal(size=d)
    # each doubling or halving of magnification relative to the source loses 15% of the
    # latent tissue signal (different field of view and resolvable detail)
    mag_scale = 0.85 ** abs(np.log2(s.magnification / spec.reference_magnification))
    A = np.eye(d) + s.stain_shift * (q + q.T) / 2
    b = s.scanner_shift * b_dir / np.linalg.norm(b_dir)
    if s.organ_shift:
        qo = srng.normal(size=(d, d)) / np.sqrt(d)
        A = A + s.organ_shift * (qo + qo.T) / 2
        bo = srng.normal(size=d)
        b = b + s.organ_shift * bo / np.linalg.norm(bo)
    return mag_scale * A, b


def generate_cohort(spec: BenchmarkSpec) -> Cohort:
    rng = np.random.default_rng(spec.seed)
    K, d = len(spec.class_names), spec.dim
    u = rng.normal(size=d)
    u /= np.linalg.norm(u)
    means = np.stack([spec.class_sep * k * u + 0.35 * rng.normal(size=d) for k in range(K)])
    chol = np.eye(d) + 0.25 * rng.normal(size=(d, d)) / np.sqrt(d)

    sites = {}
    for s in spec.sites:
        srng = np.random.default_rng([spec.seed, _stable_hash(s.name)])
        p = np.asarray(s.prevalence, dtype=float)
        if len(p) != K or not np.isclose(p.sum(), 1.0):
            raise ValueError(f"{s.name}: prevalence must have {K} entries summing to 1")
        y_true = srng.choice(K, size=s.n, p=p)
        z = means[y_true] + srng.normal(size=(s.n, d)) @ chol.T
        M, b = _acquisition(s, spec, srng)
        X = z @ M.T + b + s.sensor_noise * srng.normal(size=(s.n, d))

        y_obs = y_true.copy()
        flip = srng.random(s.n) < s.label_noise
        step = np.where(srng.random(s.n) < 0.5, -1, 1)
        y_obs[flip] = np.clip(y_true[flip] + step[flip], 0, K - 1)

        meta = {k: v for k, v in asdict(s).items() if k not in ("n", "prevalence")}
        meta["true_prevalence"] = p.tolist()
        meta["task"] = spec.task
        sites[s.name] = SiteData(s.name, X, y_obs, meta)
    return Cohort(sites, tuple(spec.class_names))


def _stable_hash(text: str) -> int:
    """Process-independent hash (Python's built-in ``hash`` is salted per process)."""
    h = 2166136261
    for ch in text.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h


__all__ = ["SiteSpec", "BenchmarkSpec", "default_benchmark", "cross_cancer_benchmark",
           "generate_cohort"]
