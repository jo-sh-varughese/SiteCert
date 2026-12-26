"""Aperio header (ScanScope ID, scan date, MPP) of every IMP slide, read from the first IFD with
three range requests per slide (resumable). Opening the slide with tifffile instead also pulls the
level-0 tile tables, which took minutes per slide over the IMP server. The IMP README states two GT450 scanners; the Week 2 pilot headers showed
four ScanScope IDs, so the scanner becomes an IMP sub-site key.

    python scripts/imp_scanner_headers.py   ->  data/meta/imp/scanner_headers.json (git-ignored)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sitecert.workspace import activate  # noqa: E402

activate()

import struct  # noqa: E402

from sitecert.data.cervical import load_all  # noqa: E402
from sitecert.data.stream import _session  # noqa: E402

OUT = ROOT / "data" / "meta" / "imp" / "scanner_headers.json"


def first_description(url: str, session) -> str:
    """ImageDescription (tag 270) of the first IFD of a classic or BigTIFF file."""
    def get(start: int, n: int) -> bytes:
        r = session.get(url, headers={"Range": f"bytes={start}-{start + n - 1}"}, timeout=60)
        r.raise_for_status()
        return r.content
    head = get(0, 16)
    if head[:2] != b"II":
        raise ValueError("not a little-endian TIFF")
    if head[2:4] == b"+\x00":                                     # BigTIFF
        off = struct.unpack("<Q", head[8:16])[0]
        ifd = get(off, 8 + 20 * 64)
        n = struct.unpack("<Q", ifd[:8])[0]
        entries = [struct.unpack("<HHQQ", ifd[8 + 20 * i:28 + 20 * i]) for i in range(n)]
    else:
        off = struct.unpack("<I", head[4:8])[0]
        ifd = get(off, 2 + 12 * 64)
        n = struct.unpack("<H", ifd[:2])[0]
        entries = [struct.unpack("<HHII", ifd[2 + 12 * i:14 + 12 * i]) for i in range(n)]
    for tag, _typ, count, value in entries:
        if tag == 270:
            return get(value, count).rstrip(b"\x00").decode("latin-1")
    raise ValueError("no ImageDescription in the first IFD")


def parse(desc: str) -> dict:
    return {k.strip(): v.strip() for k, _, v in
            (f.partition("=") for f in desc.split("|")[1:]) if k.strip()}


def main() -> None:
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    slides = [s for s in load_all() if s.cohort == "imp"]
    todo = [s for s in slides if s.slide_id not in done]
    print(f"{len(done)} cached, {len(todo)} to read", flush=True)
    session = _session()
    for n, s in enumerate(todo, 1):
        try:
            h = parse(first_description(s.url, session))
            done[s.slide_id] = {k: h.get(k) for k in ("ScanScope ID", "Date", "Time", "AppMag", "MPP")}
        except Exception as e:  # noqa: BLE001 -- log and continue; resumable
            print(f"FAILED {s.slide_id}: {type(e).__name__}: {e}", flush=True)
            continue
        if n % 25 == 0 or n == len(todo):
            OUT.write_text(json.dumps(done, indent=0))
            print(f"{len(done)} / {len(slides)}", flush=True)
    OUT.write_text(json.dumps(done, indent=0))


if __name__ == "__main__":
    main()
