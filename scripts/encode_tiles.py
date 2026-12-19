"""Encode the tile cache (``data/tiles``) into slide feature files (resumable).

    python scripts/encode_tiles.py --encoder lunit_bt_rn50 [--out data/features/week2_lunit_bt_rn50]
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
    args = ap.parse_args()
    out = args.out or f"data/features/week2_{args.encoder}"
    encode_cache(args.tiles, out, Encoder(args.encoder))


if __name__ == "__main__":
    main()
