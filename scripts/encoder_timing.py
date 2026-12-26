"""Week 3 (Wed): clean CPU timing of the three encoders on cached tiles (no network, idle machine).

    python scripts/encoder_timing.py [--per-cohort 2]  ->  results/week3/encoder_timing.json

The bulk encode ran alongside fetch workers, so its per-run timings in encoder.json are inflated
by CPU contention; this benchmark is the figure reported. Two slides per cohort (64 tiles each)
are encoded once after a warm-up batch.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sitecert.workspace import activate  # noqa: E402

activate()

import numpy as np  # noqa: E402

from sitecert.data.stream import Encoder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=["lunit_bt_rn50", "phikon", "resnet50"])
    ap.add_argument("--per-cohort", type=int, default=2)
    args = ap.parse_args()
    recs = [json.loads(l) for l in (ROOT / "data/tiles/index.jsonl").read_text().splitlines() if l.strip()]
    pick, seen = [], {}
    for r in sorted(recs, key=lambda r: r["slide_id"]):
        if seen.get(r["source"], 0) < args.per_cohort and r["n_tiles"] == 64:
            pick.append(r)
            seen[r["source"]] = seen.get(r["source"], 0) + 1
    tiles = np.concatenate([np.load(ROOT / "data/tiles" / r["source"] / f"{r['slide_id']}.npy") for r in pick])
    res = {"tiles": int(len(tiles)), "slides": [r["slide_id"] for r in pick],
           "cpu": platform.processor(), "logical_cpus": os.cpu_count(), "encoders": {}}
    for name in args.encoders:
        enc = Encoder(name)
        enc(tiles[:32])                                   # warm-up
        t0 = time.perf_counter()
        emb = enc(tiles)
        dt = time.perf_counter() - t0
        res["encoders"][name] = {"s_per_tile": round(dt / len(tiles), 4), "dim": int(emb.shape[1]),
                                 "s_per_slide_k64": round(64 * dt / len(tiles), 2)}
        print(name, res["encoders"][name], flush=True)
        del enc
    out = ROOT / "results" / "week3" / "encoder_timing.json"
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
