"""Week 2 (Wed): measured CPU throughput of candidate tile encoders on real cervical tiles.

    python scripts/encoder_benchmark.py [--k 64] [--out results/week2/encoder_benchmark.json]

Tiles are sampled remotely (zero disk) from one TCGA-CESC and one IMP slide at 0.5 um/px, so
the same run also measures the network cost of a tile-range slide. Each encoder is timed on
the same tiles after one warm-up batch.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sitecert.workspace import activate  # noqa: E402

activate()

import numpy as np  # noqa: E402
import tifffile  # noqa: E402

from sitecert.data.stream import ENCODERS, Encoder, HTTPRangeFile, http_fetcher, sample_tiles  # noqa: E402

SLIDES = {
    "tcga_cesc:VS": "https://api.gdc.cancer.gov/data/821e284e-0846-466e-862a-3d8e80cc4b3a",
    "imp:PRT": "https://open-datasets.inesctec.pt/6a4HTs0Y/slides/cervix_002.svs",
}


def fetch_tiles(url: str, k: int) -> tuple[np.ndarray, dict]:
    t0 = time.time()
    raw = HTTPRangeFile(url)
    f = io.BufferedReader(raw, buffer_size=256 * 1024)
    with tifffile.TiffFile(f) as tif:
        t_open = time.time() - t0
        tiles, info = sample_tiles(tif, k, seed=0, fetcher=lambda page: http_fetcher(url, page))
    info.update(open_s=round(t_open, 1), total_s=round(time.time() - t0, 1),
                header_mb=round(len(raw.cache) * raw.block / 1e6, 1), file_gb=round(raw.size / 1e9, 2))
    return tiles, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--out", default="results/week2/encoder_benchmark.json")
    ap.add_argument("--encoders", nargs="+", default=["resnet50", "lunit_bt_rn50", "phikon"])
    args = ap.parse_args()
    cache = Path(".cache/week2_tiles.npz")
    io_stats = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        tiles, io_stats = z["tiles"], z["io"].item()
    else:
        parts = []
        for key, url in SLIDES.items():
            t, info = fetch_tiles(url, args.k)
            print(key, info, flush=True)
            io_stats[key] = info
            parts.append(t)
        tiles = np.concatenate(parts)            # all 224 px after the common centre crop
        np.savez(cache, tiles=tiles, io=np.array(io_stats, dtype=object))
    res = {"machine": {"cpu": platform.processor(), "logical_cpus": os.cpu_count()},
           "n_tiles": int(len(tiles)), "tile_px": list(tiles.shape[1:3]), "io": io_stats,
           "encoders": {}}
    for name in args.encoders:
        assert name in ENCODERS
        enc = Encoder(name)
        enc(tiles[:8])                                   # warm-up (and weight download)
        t0 = time.time()
        feats = enc(tiles)
        dt = time.time() - t0
        res["encoders"][name] = {"s_per_tile": round(dt / len(tiles), 4), "dim": int(feats.shape[1]),
                                 "finite": bool(np.isfinite(feats.astype(np.float32)).all())}
        print(name, res["encoders"][name], flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
