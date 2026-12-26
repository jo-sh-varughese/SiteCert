"""Slide and tile quality control on the tile cache (Week 3).

Each cached tile is flagged as

* **blank**: tissue covers less than ``min_tissue`` of the patch (the sampler's mask is computed
  on a thumbnail, so a selected block can still be mostly background at full resolution);
* **pen**: more than ``max_pen`` of the pixels are marker ink. Ink is green/teal (hue 70-200 deg,
  saturation > 0.25) or blue (hue 200-235 deg, saturation > 0.4). Haematoxylin sits at hue
  >= 236 deg, so it is not flagged. Thresholds were tuned on the 16 most ink-like pilot tiles,
  labelled by eye (16/16 agreement; ``results/week3/qc_pen_check.json``), and checked on
  held-out tiles of the full cache (``results/week3/qc_summary.md``);
* **blur**: variance of the Laplacian of the grey image below ``min_lapvar``. The cut-off is
  calibrated on the pilot cache: 95% of tiles defocused with sigma = 2 px (the stress test's
  moderate defocus) fall below 30 at every site, while the 5th percentile of clean tiles is
  above 100 at Glasgow, IMP and TCGA (the one pilot TissueNet slide had many background tiles).

A slide is excluded when the sampler found fewer than ``k`` tissue blocks (the slide cannot
supply K independent tiles) or when fewer than ``min_keep`` tiles survive QC. Kept tiles are the
only ones pooled into slide embeddings downstream.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import laplace

from sitecert.data.stream import tissue_mask


@dataclass(frozen=True)
class QCSpec:
    min_tissue: float = 0.25
    max_pen: float = 0.02
    min_lapvar: float = 30.0
    k: int = 64
    min_keep: int = 32


def _hsv(tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hue (deg), saturation and value in float32; matches skimage's rgb2hsv, ~20x faster."""
    rgb = tiles[..., :3].astype(np.float32) / 255
    mx, mn = rgb.max(-1), rgb.min(-1)
    delta = mx - mn
    safe = np.where(delta > 0, delta, 1)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hue = np.where(mx == r, ((g - b) / safe) % 6, np.where(mx == g, (b - r) / safe + 2, (r - g) / safe + 4))
    hue = np.where(delta > 0, hue * 60, 0)
    sat = np.where(mx > 0, delta / np.where(mx > 0, mx, 1), 0)
    return hue, sat, mx


def pen_fraction(tiles: np.ndarray) -> np.ndarray:
    hue, sat, val = _hsv(tiles)
    ink = ((hue >= 70) & (hue < 200) & (sat > 0.25)) | ((hue >= 200) & (hue < 235) & (sat > 0.4))
    return (ink & (val > 0.15)).mean(axis=(1, 2))


def laplacian_variance(tiles: np.ndarray) -> np.ndarray:
    grey = tiles[..., :3].astype(np.float32).mean(-1)
    return np.array([laplace(g).var() for g in grey])


def tile_qc(tiles: np.ndarray, spec: QCSpec = QCSpec()) -> dict[str, np.ndarray]:
    tissue = tissue_mask(tiles).mean(axis=(1, 2))
    pen = pen_fraction(tiles[:, ::2, ::2])          # an area fraction: every 2nd pixel suffices
    lapvar = laplacian_variance(tiles)
    blank = tissue < spec.min_tissue
    inked = pen > spec.max_pen
    blur = (lapvar < spec.min_lapvar) & ~blank      # a blank tile is also smooth; count it once
    return {"tissue": tissue, "pen": pen, "lapvar": lapvar, "blank": blank, "inked": inked,
            "blur": blur, "keep": ~(blank | inked | blur)}


def slide_qc(rec: dict, tiles: np.ndarray, spec: QCSpec = QCSpec()) -> dict:
    q = tile_qc(tiles, spec)
    reasons = []
    if rec.get("tissue_blocks", spec.k) < spec.k or len(tiles) < spec.k:
        reasons.append(f"tissue_blocks {rec.get('tissue_blocks')} < K={spec.k}")
    if int(q["keep"].sum()) < spec.min_keep:
        reasons.append(f"kept {int(q['keep'].sum())} < {spec.min_keep} tiles")
    return {"slide_id": rec["slide_id"], "source": rec["source"], "site": rec["site"],
            "subsite": rec.get("subsite", ""), "label": rec["label"], "n_tiles": int(len(tiles)),
            "n_blank": int(q["blank"].sum()), "n_pen": int(q["inked"].sum()),
            "n_blur": int(q["blur"].sum()), "n_keep": int(q["keep"].sum()),
            "median_lapvar": float(np.median(q["lapvar"])) if len(tiles) else 0.0,
            "keep_idx": np.flatnonzero(q["keep"]).tolist(),
            "excluded": bool(reasons), "reasons": reasons}


def run(tile_dir: str | Path, spec: QCSpec = QCSpec(), log=print) -> list[dict]:
    """QC every cached slide; writes ``tile_dir/qc.jsonl`` (resumable, keyed by slide and spec)."""
    tile_dir = Path(tile_dir)
    out = tile_dir / "qc.jsonl"
    tag = json.dumps(asdict(spec), sort_keys=True)
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("spec") == tag:
                    done[r["slide_id"]] = r
    recs = [json.loads(l) for l in (tile_dir / "index.jsonl").read_text().splitlines() if l.strip()]
    seen = set()
    rows = []
    for rec in recs:
        sid = rec["slide_id"]
        if sid in seen:
            continue
        seen.add(sid)
        if sid in done:
            rows.append(done[sid])
            continue
        tiles = np.load(tile_dir / rec["source"] / f"{sid}.npy")
        row = {**slide_qc(rec, tiles, spec), "spec": tag}
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        rows.append(row)
    log(f"QC: {len(rows)} slides, {len(rows) - len(done)} new, "
        f"{sum(r['excluded'] for r in rows)} excluded")
    return rows


def load_keep(tile_dir: str | Path, spec: QCSpec = QCSpec()) -> dict[str, dict]:
    """slide_id -> QC row for the given spec (empty if QC has not been run)."""
    path = Path(tile_dir) / "qc.jsonl"
    tag = json.dumps(asdict(spec), sort_keys=True)
    if not path.exists():
        return {}
    rows = (json.loads(l) for l in path.read_text().splitlines() if l.strip())
    return {r["slide_id"]: r for r in rows if r.get("spec") == tag}
