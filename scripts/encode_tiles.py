"""Encode the tile cache (``data/tiles``) into slide feature files (resumable).

    python scripts/encode_tiles.py --encoder lunit_bt_rn50 [--tag week3]  ->  data/features/week3_lunit_bt_rn50
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sitecert.workspace import activate  # noqa: E402

activate()

from sitecert.data.stream import ENCODERS, Encoder, encode_cache  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="lunit_bt_rn50", choices=ENCODERS)
    ap.add_argument("--tiles", default="data/tiles")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="week3")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    out = args.out or f"data/features/{args.tag}_{args.encoder}"
    encode_cache(args.tiles, out, Encoder(args.encoder, threads=args.threads))


if __name__ == "__main__":
    main()
