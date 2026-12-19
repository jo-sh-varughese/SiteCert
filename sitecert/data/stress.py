"""Controlled low-resource acquisition stress test (Paper 1, Week 2 specification).

No public Indian cervical histology cohort exists, so Paper 1 simulates lower-resource
acquisition on real tiles from the four cohorts and reports it as a simulation, not as a
characterisation of any laboratory. Four factors, each with a fixed severity grid:

* **Stain** (HED space): every channel s -> s * (1 + a) + b with a, b ~ U[-sigma, sigma],
  drawn once per slide. sigma = 0.05 (HED-light) and 0.2 (HED-strong) are the published
  augmentation ranges of Tellez et al. (2019), [tellez2019quantifying]; 0.1 is the midpoint.
* **Defocus** (lower-NA optics, focus error): Gaussian blur, sigma in pixels at 0.5 um/px.
* **Recompression** (low-bandwidth telepathology): JPEG at decreasing quality.
* **Prevalence**: the site's class prior is replaced by a scenario prior (label shift only).
  The three scenarios are illustrative settings chosen to span screening-like to
  oncology-referral case mixes; they are not estimates for any population.

Every perturbation is a deterministic function of (tiles, severity, seed), so the stress test is
reproducible, and every slide gets one draw (stain drift is a per-slide, not per-tile, effect).
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np

STAIN_SIGMA = {"none": 0.0, "light": 0.05, "medium": 0.1, "strong": 0.2}
BLUR_SIGMA_PX = {"none": 0.0, "mild": 1.0, "moderate": 2.0, "severe": 3.0}
JPEG_QUALITY = {"none": None, "q80": 80, "q50": 50, "q20": 20}
# normal / LSIL / HSIL / cancer. Illustrative case mixes, not population estimates.
PREVALENCE = {
    "screening_like": (0.70, 0.20, 0.08, 0.02),
    "colposcopy_referral": (0.35, 0.35, 0.22, 0.08),
    "oncology_referral": (0.10, 0.20, 0.30, 0.40),
}


@dataclass(frozen=True)
class StressSpec:
    stain: str = "none"
    blur: str = "none"
    jpeg: str = "none"

    @property
    def name(self) -> str:
        return f"stain={self.stain},blur={self.blur},jpeg={self.jpeg}"


def hed_perturb(tiles: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Per-slide HED perturbation of uint8 RGB tiles (n, h, w, 3)."""
    if sigma == 0:
        return tiles
    from skimage.color import hed2rgb, rgb2hed
    a = rng.uniform(-sigma, sigma, 3)
    b = rng.uniform(-sigma, sigma, 3)
    out = np.empty_like(tiles)
    for i, t in enumerate(tiles):
        hed = rgb2hed(t)
        # scale the additive term by each channel's range so b is a relative intensity shift
        rng_c = hed.reshape(-1, 3).max(0) - hed.reshape(-1, 3).min(0) + 1e-6
        hed = hed * (1 + a) + b * rng_c
        out[i] = np.clip(hed2rgb(hed) * 255, 0, 255).astype(np.uint8)
    return out


def blur(tiles: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px == 0:
        return tiles
    from scipy.ndimage import gaussian_filter
    return np.stack([np.clip(gaussian_filter(t.astype(np.float32), (sigma_px, sigma_px, 0)),
                             0, 255).astype(np.uint8) for t in tiles])


def jpeg(tiles: np.ndarray, quality: int | None) -> np.ndarray:
    if quality is None:
        return tiles
    from PIL import Image
    out = []
    for t in tiles:
        buf = io.BytesIO()
        Image.fromarray(t).save(buf, format="JPEG", quality=quality)
        out.append(np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")))
    return np.stack(out)


def apply(tiles: np.ndarray, spec: StressSpec, seed: int) -> np.ndarray:
    """Apply stain, then defocus, then recompression (the acquisition order)."""
    rng = np.random.default_rng(seed)
    x = hed_perturb(tiles, STAIN_SIGMA[spec.stain], rng)
    x = blur(x, BLUR_SIGMA_PX[spec.blur])
    return jpeg(x, JPEG_QUALITY[spec.jpeg])


def single_factor_grid() -> list[StressSpec]:
    """The pre-specified grid: each factor alone at each severity, plus one combined
    worst case. 3 + 3 + 3 + 1 = 10 conditions besides the clean reference."""
    grid = [StressSpec(stain=s) for s in STAIN_SIGMA if s != "none"]
    grid += [StressSpec(blur=s) for s in BLUR_SIGMA_PX if s != "none"]
    grid += [StressSpec(jpeg=s) for s in JPEG_QUALITY if s != "none"]
    grid.append(StressSpec("strong", "moderate", "q50"))
    return grid


def resample_to_prior(y: np.ndarray, prior: tuple[float, ...], n: int,
                      rng: np.random.Generator) -> np.ndarray:
    """Indices of a size-``n`` sample whose class mix matches ``prior`` (with replacement only
    inside a class whose quota exceeds its count). Label shift only: p(x | y) is untouched."""
    prior = np.asarray(prior, float) / np.sum(prior)
    counts = np.floor(prior * n).astype(int)
    counts[np.argmax(prior)] += n - counts.sum()
    idx = []
    for k, c in enumerate(counts):
        members = np.flatnonzero(y == k)
        if c == 0:
            continue
        if len(members) == 0:
            raise ValueError(f"class {k} absent but prior requests {c} cases")
        idx.append(rng.choice(members, c, replace=c > len(members)))
    return rng.permutation(np.concatenate(idx))
