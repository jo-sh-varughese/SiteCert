"""Measured fetch and encoding throughput (Week 2) and projected time per download tier.

    python reports/week2_throughput.py  ->  results/week2/throughput.md and .json

Per-slide wall time comes from ``data/tiles/index.jsonl`` (one record per fetched slide); encoder
cost from ``results/week2/encoder_benchmark.json``. Full-download sources are projected from the
measured bytes per second, tile-range sources from the median seconds per slide. Projections
assume one sequential job per source and the throughput observed on 19 Dec 2026; they are
planning estimates, not guarantees.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TIERS = {"minimal 260 GB": "manifest_minimal_260gb.csv", "reduced 430 GB": "manifest_reduced_430gb.csv",
         "lean 650 GB": "manifest_lean_650gb.csv"}


def main() -> None:
    recs = [json.loads(l) for l in (ROOT / "data/tiles/index.jsonl").read_text().splitlines() if l.strip()]
    enc = json.loads((ROOT / "results/week2/encoder_benchmark.json").read_text())
    src = {}
    for s in sorted({r["source"] for r in recs}):
        rr = [r for r in recs if r["source"] == s]
        sec = np.array([r["seconds"] for r in rr])
        row = {"slides": len(rr), "median_s": float(np.median(sec)), "min_s": float(sec.min()),
               "max_s": float(sec.max()), "effective_mpp": sorted({r["effective_mpp"] for r in rr})}
        fetched = [r["bytes_fetched"] for r in rr if r.get("bytes_fetched")]
        if fetched:
            row["mb_fetched_median"] = float(np.median(fetched) / 1e6)
        if s in ("glasgow", "tissuenet"):
            row["mb_per_s"] = float(np.median([r["bytes_est"] / r["seconds"] / 1e6 for r in rr]))
        src[s] = row
    s_tile = enc["encoders"]["lunit_bt_rn50"]["s_per_tile"]
    proj = {}
    for tier, fn in TIERS.items():
        path = ROOT / "data/manifest" / fn
        if not path.exists():
            continue
        items = list(csv.DictReader(open(path, encoding="utf-8")))
        hours = {}
        for s, row in src.items():
            it = [i for i in items if i["source"] == s]
            if s in ("glasgow", "tissuenet"):
                hours[s] = sum(int(i["bytes_est"]) for i in it) / 1e6 / row["mb_per_s"] / 3600
            else:
                hours[s] = len(it) * row["median_s"] / 3600
        enc_h = len(items) * 64 * s_tile / 3600
        proj[tier] = {"slides": len(items), "hours_by_source": hours,
                      "wall_hours_parallel": max(hours.values()), "encode_hours": enc_h}
    out = {"sources": src, "encoders": enc["encoders"], "projection": proj}
    dst = ROOT / "results/week2"
    (dst / "throughput.json").write_text(json.dumps(out, indent=2))
    L = ["# Measured throughput, 19 Dec 2026 (generated)\n",
         "| source | slides fetched | median s/slide [min, max] | MB fetched/slide (tile reads) | MB/s (full downloads) | effective um/px |",
         "|---|---|---|---|---|---|"]
    for s, r in src.items():
        L.append(f"| {s} | {r['slides']} | {r['median_s']:.0f} [{r['min_s']:.0f}, {r['max_s']:.0f}] | "
                 f"{r.get('mb_fetched_median', float('nan')):.1f} | {r.get('mb_per_s', float('nan')):.2f} | "
                 f"{', '.join(f'{m:.3f}' for m in r['effective_mpp'])} |")
    L += ["\n| encoder | s/tile (CPU) | dim |", "|---|---|---|"]
    for e, r in enc["encoders"].items():
        L.append(f"| {e} | {r['s_per_tile']:.3f} | {r['dim']} |")
    L += ["\n## Projected fetch time per tier (one job per source in parallel, K = 64)\n",
          "| tier | slides | " + " | ".join(src) + " | wall time | encoding (Lunit) |",
          "|---|---|" + "---|" * len(src) + "---|---|"]
    for t, p in proj.items():
        L.append(f"| {t} | {p['slides']} | " + " | ".join(f"{p['hours_by_source'][s]:.0f} h" for s in src)
                 + f" | {p['wall_hours_parallel'] / 24:.1f} days | {p['encode_hours']:.1f} h |")
    (dst / "throughput.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
