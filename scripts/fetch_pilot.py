"""Background tile fetch for a stratified subset of one cohort (resumable).

    python scripts/fetch_pilot.py --cohort tcga_cesc --site VS --n 20
    python scripts/fetch_pilot.py --cohort glasgow --n 16          # 2 per staining site
    python scripts/fetch_pilot.py --cohort tissuenet --site S01 --n 12
    python scripts/fetch_pilot.py --cohort imp --n 30
    python scripts/fetch_pilot.py --cohort imp --n 534 --shard 0/3   # one of three parallel workers
    python scripts/fetch_pilot.py --cohort glasgow --slides IC-CX-01867-01   # retry named slides

Labeled slides are drawn class-stratified (Glasgow: staining site x class) with a fixed seed and
fetched in a seeded shuffled order, so a run cut short stays class-representative. Tiles go to
``data/tiles/<cohort>/``; nothing else is written.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sitecert.workspace import activate  # noqa: E402

activate()

import numpy as np  # noqa: E402

from sitecert.data.cervical import load_all  # noqa: E402
from sitecert.data.manifest import _item, _stratified  # noqa: E402
from sitecert.data.stream import fetch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=["tcga_cesc", "glasgow", "tissuenet", "imp"])
    ap.add_argument("--site", default=None)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/tiles")
    ap.add_argument("--shard", default="0/1", help="i/n: fetch every n-th slide from offset i")
    ap.add_argument("--slides", default="", help="comma-separated slide ids (overrides --n)")
    args = ap.parse_args()
    items = [_item(s) for s in load_all() if s.cohort == args.cohort and s.label is not None
             and (args.site is None or s.site == args.site)]
    key = (lambda i: (i.subsite, i.label)) if args.cohort == "glasgow" else (lambda i: i.label)
    rng = np.random.default_rng(args.seed)
    pick = _stratified(items, min(args.n, len(items)), key, rng)
    # fetch in a shuffled order so that a run cut short is still class-representative
    pick = [pick[j] for j in rng.permutation(len(pick))]
    if args.slides:
        want = set(args.slides.split(","))
        pick = [i for i in items if i.slide_id in want]
    i_shard, n_shard = map(int, args.shard.split("/"))
    pick = pick[i_shard::n_shard]
    print(f"{args.cohort}:{args.site or '*'} {len(pick)} of {len(items)} slides, "
          f"~{sum(i.bytes_est for i in pick) / 1e9:.1f} GB to read", flush=True)
    stats = fetch([vars(i) for i in pick], args.out, k=args.k,
                  log=lambda m: print(m, flush=True))
    print(stats, flush=True)


if __name__ == "__main__":
    main()
