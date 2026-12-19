"""Seed stability of the semi-synthetic benchmark (Week 2, Fri): mean and range over seeds.

    python reports/seed_stability.py [results/week2/benchmark_seed0 ...]
    ->  results/week2/seed_stability.md and .json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main(dirs: list[str]) -> None:
    runs = [json.loads((Path(d) / "results.json").read_text()) for d in dirs]
    sites = [s["site"] for s in runs[0]["sites"]]
    rows, out = [], {}
    for name in sites:
        per = [next(s for s in r["sites"] if s["site"] == name) for r in runs]
        get = lambda f: np.array([f(s) for s in per], float)  # noqa: E731
        m = {
            "verdicts": [s["audit"]["verdict"] for s in per],
            "coverage_source": get(lambda s: s["conformal"]["source split"]["coverage"]),
            "ece_before": get(lambda s: s["certificate"]["metrics_before"]["ece"]),
            "ece_after": get(lambda s: s["certificate"]["metrics_after"]["ece"]),
            "nstar_fit": get(lambda s: s["certificate"]["n_star"]["recalibration_fit"] or np.nan),
            "n_required": get(lambda s: s["certificate"]["n_required"] or np.nan),
            "status": [s["certificate"]["status"] for s in per],
        }
        out[name] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in m.items()}
        fmt = lambda a, p=3: (f"{np.nanmean(a):.{p}f} [{np.nanmin(a):.{p}f}, {np.nanmax(a):.{p}f}]"  # noqa: E731
                              if np.isfinite(a).any() else "n/a")
        agree = len(set(m["verdicts"])) == 1
        rows.append(f"| {name} | {m['verdicts'][0] if agree else ' / '.join(m['verdicts'])} | "
                    f"{'yes' if agree else 'no'} | {fmt(m['coverage_source'])} | "
                    f"{fmt(m['ece_before'])} | {fmt(m['ece_after'])} | {fmt(m['nstar_fit'], 0)} | "
                    f"{fmt(m['n_required'], 0)} |")
    n_agree = sum(len(set(v["verdicts"])) == 1 for v in out.values())
    md = [f"# Benchmark seed stability ({len(runs)} seeds, generated)\n",
          f"Seeds: {', '.join(str(r['config']['seed']) for r in runs)}. Mean [min, max] over seeds. "
          f"Drift verdicts identical across seeds at {n_agree} of {len(sites)} sites.\n",
          "| site | drift verdict | stable | coverage, source-calibrated (nominal 0.90) | ECE before | "
          "ECE after | N*_fit | N_required |", "|---|---|---|---|---|---|---|---|", *rows]
    dst = ROOT / "results" / "week2"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "seed_stability.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (dst / "seed_stability.json").write_text(json.dumps(out, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1:] or [str(ROOT / "results" / "week2" / f"benchmark_seed{s}") for s in range(3)])
