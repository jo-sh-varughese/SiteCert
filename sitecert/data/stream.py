"""Streamed tile sampling and feature extraction with bounded disk use.

Per slide: open (remotely, or from a single temporary file), build a tissue mask on a low
pyramid level, pick K tissue tiles deterministically on the TIFF tile grid of the level closest
to the target resolution, decode only those tiles, embed them with a frozen encoder, save the
features, and delete any temporary file. Peak disk use is one slide; slides are never kept.

Access modes (see ``sitecert.data.manifest``):
* ``tile-range``: TCGA ``.svs`` on GDC, read directly over HTTP range requests (no disk);
* ``full-temp``: TissueNet ZIP members are stream-decompressed to one temporary file on the
  project drive; Glasgow ``.isyntax`` needs an iSyntax reader (not yet installed).
"""
from __future__ import annotations

import io
import json
import re
import shutil
import tempfile
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import tifffile

from sitecert.data.synthetic import _stable_hash
from sitecert.workspace import disk_guard

TARGET_MPP = 0.5          # ~20x
DEFAULT_BASE_MPP = 0.25   # used when the file does not state its resolution


def _base_mpp(tif: tifffile.TiffFile) -> float:
    desc = tif.pages[0].description or ""
    m = re.search(r"MPP\s*=\s*([0-9.]+)", desc)          # Aperio .svs
    if m:
        return float(m.group(1))
    tag = tif.pages[0].tags.get("XResolution")
    unit = tif.pages[0].tags.get("ResolutionUnit")
    if tag and unit and unit.value == 3:                  # pixels per centimetre
        num, den = tag.value
        if num:
            return 1e4 * den / num
    return DEFAULT_BASE_MPP


def _levels(tif: tifffile.TiffFile) -> list:
    s = tif.series[0]
    return [lv.keyframe for lv in s.levels]


def tissue_mask(rgb: np.ndarray, white: int = 215, min_spread: int = 15) -> np.ndarray:
    """Tissue = not near-white and not grey (H&E is coloured)."""
    rgb = rgb[..., :3].astype(np.int16)
    return (rgb.mean(-1) < white) & ((rgb.max(-1) - rgb.min(-1)) > min_spread)


def local_fetcher(page):
    """Raw tile bytes from the open file handle (local or temporary file)."""
    fh = page.parent.filehandle

    def fetch(indices: list[int]) -> list[bytes]:
        out = []
        for i in indices:
            fh.seek(page.dataoffsets[i])
            out.append(fh.read(page.databytecounts[i]))
        return out
    return fetch


def _get_range(session, url: str, start: int, end: int, tries: int = 5) -> bytes:
    """GET bytes [start, end] with retries on dropped connections and throttling."""
    import requests
    for attempt in range(tries):
        try:
            r = session.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
            if r.status_code in (200, 206):
                return r.content[: end - start + 1]
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(min(2 ** attempt, 20))
    raise IOError(f"range {start}-{end} failed after {tries} attempts: {url}")


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only remote file using only ranged GETs (no HEAD request, which GDC
    rejects), with a small block cache for TIFF headers and low-resolution levels."""

    def __init__(self, url: str, block: int = 256 * 1024, max_blocks: int = 256):
        import requests
        self.url, self.block, self.max_blocks = url, block, max_blocks
        self.s = _session()
        for attempt in range(5):
            try:
                r = self.s.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
                if r.status_code == 206 and "Content-Range" in r.headers:
                    self.size = int(r.headers["Content-Range"].split("/")[-1])
                    break
            except requests.ConnectionError:
                pass
            time.sleep(2 ** attempt)
        else:
            raise IOError(f"cannot size remote file {url}")
        self.pos, self.cache = 0, {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, pos: int, whence: int = 0) -> int:
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + pos
        return self.pos

    def tell(self) -> int:
        return self.pos

    def _block(self, b: int) -> bytes:
        if b not in self.cache:
            if len(self.cache) >= self.max_blocks:
                self.cache.pop(next(iter(self.cache)))
            start = b * self.block
            self.cache[b] = _get_range(self.s, self.url, start, min(start + self.block, self.size) - 1)
        return self.cache[b]

    def readinto(self, buf) -> int:
        n = min(len(buf), max(0, self.size - self.pos))
        out, got = memoryview(buf), 0
        while got < n:
            b, off = divmod(self.pos, self.block)
            chunk = self._block(b)[off: off + n - got]
            out[got: got + len(chunk)] = chunk
            got += len(chunk)
            self.pos += len(chunk)
        return got


def _session():
    """Session that survives GDC dropping reused connections: fresh connection per request
    (``Connection: close``) plus transport-level retries with backoff."""
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=Retry(
        total=6, connect=6, read=6, backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))))
    s.headers["Connection"] = "close"
    return s


def merge_ranges(spans: list[tuple[int, int]], max_gap: int = 1 << 20,
                 max_span: int = 8 << 20) -> list[tuple[int, int]]:
    """Merge sorted (start, end) byte spans whose gap is at most ``max_gap``."""
    merged: list[list[int]] = []
    for st, en in sorted(spans):
        if merged and st - merged[-1][1] <= max_gap and en - merged[-1][0] <= max_span:
            merged[-1][1] = max(merged[-1][1], en)
        else:
            merged.append([st, en])
    return [tuple(m) for m in merged]


def http_fetcher(url: str, page, workers: int = 8):
    """Raw tile bytes via HTTP range requests: nearby tiles are fetched in one merged request,
    merged requests run in parallel, and each tile is sliced out of its request."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    local = threading.local()

    def get(span: tuple[int, int]) -> bytes:
        if not hasattr(local, "s"):
            local.s = _session()
        return _get_range(local.s, url, span[0], span[1])

    def fetch(indices: list[int]) -> list[bytes]:
        spans = {i: (int(page.dataoffsets[i]), int(page.dataoffsets[i] + page.databytecounts[i] - 1))
                 for i in indices}
        blocks = merge_ranges(list(spans.values()))
        with ThreadPoolExecutor(workers) as ex:
            data = dict(zip(blocks, ex.map(get, blocks)))
        out = []
        for i in indices:
            st, en = spans[i]
            blk = next(b for b in blocks if b[0] <= st and en <= b[1])
            out.append(data[blk][st - blk[0]: en - blk[0] + 1])
        fetch.requests = len(blocks)
        return out
    return fetch


def _decode(page, data: bytes, index: int) -> np.ndarray:
    tile, _, _ = page.decode(data, index, jpegtables=page.jpegtables)
    return np.asarray(tile).reshape(page.tilelength, page.tilewidth, -1)[..., :3]


def sample_tiles(tif: tifffile.TiffFile, k: int, seed: int, target_mpp: float = TARGET_MPP,
                 min_tissue: float = 0.5, fetcher=None) -> tuple[np.ndarray, dict]:
    """Return up to ``k`` tissue patches (k, t, t, 3) at about ``target_mpp``.

    The pyramid level at or just finer than the target is used. When it is finer by a factor
    f >= 2 (e.g. 40x pages, 20x target), blocks of f x f stored tiles are stitched and
    mean-pooled by f, so every site is sampled at the same physical resolution.
    """
    levels = _levels(tif)
    base = _base_mpp(tif)
    full_w = levels[0].imagewidth
    mpps = [base * full_w / lv.imagewidth for lv in levels]
    finer = [i for i, m in enumerate(mpps) if m <= target_mpp * 1.25]
    lvl = max(finer) if finer else 0
    page = levels[lvl]
    if not page.is_tiled:
        raise ValueError("target level is not tiled")
    f = max(1, int(round(target_mpp / mpps[lvl])))
    fetch = fetcher(page) if fetcher else local_fetcher(page)
    # tissue mask on the smallest level that is still at least 512 px wide
    thumb_lvl = max(i for i, lv in enumerate(levels) if lv.imagewidth >= 512 or i == 0)
    mask = tissue_mask(levels[thumb_lvl].asarray())
    ny = -(-page.imagelength // page.tilelength)
    nx = -(-page.imagewidth // page.tilewidth)
    by, bx = ny // f, nx // f                       # grid of f x f tile blocks
    sy, sx = mask.shape[0] / (ny * page.tilelength), mask.shape[1] / (nx * page.tilewidth)
    th, tw = page.tilelength * f, page.tilewidth * f
    cand = []
    for yb in range(by):
        row = mask[int(yb * th * sy):int((yb + 1) * th * sy) + 1]
        for xb in range(bx):
            cell = row[:, int(xb * tw * sx):int((xb + 1) * tw * sx) + 1]
            if cell.size and cell.mean() >= min_tissue:
                cand.append((yb, xb))
    rng = np.random.default_rng(seed)
    pick = [cand[i] for i in sorted(rng.permutation(len(cand))[:k].tolist())]
    idx = [(yb * f + dy) * nx + (xb * f + dx) for yb, xb in pick for dy in range(f) for dx in range(f)]
    raw = fetch(idx) if idx else []
    patches = []
    for p, (yb, xb) in enumerate(pick):
        block = np.zeros((th, tw, 3), np.float32)
        for j in range(f * f):
            dy, dx = divmod(j, f)
            block[dy * page.tilelength:(dy + 1) * page.tilelength,
                  dx * page.tilewidth:(dx + 1) * page.tilewidth] = _decode(page, raw[p * f * f + j], idx[p * f * f + j])
        if f > 1:
            block = block.reshape(page.tilelength, f, page.tilewidth, f, 3).mean(axis=(1, 3))
        patches.append(block.astype(np.uint8))
    tiles = np.stack(patches) if patches else np.zeros((0, page.tilelength, page.tilewidth, 3), np.uint8)
    info = {"level": lvl, "level_mpp": round(mpps[lvl], 4), "pool": f,
            "effective_mpp": round(mpps[lvl] * f, 4), "base_mpp": round(base, 4),
            "tile_px": [page.tilelength, page.tilewidth], "tissue_blocks": len(cand),
            "sampled": len(pick), "bytes_fetched": int(sum(len(b) for b in raw)),
            "requests": getattr(fetch, "requests", None)}
    return tiles, info


class Encoder:
    """Frozen torchvision CNN returning global-average-pooled features (float16)."""

    def __init__(self, name: str = "resnet50", threads: int | None = None):
        import torch
        import torchvision
        if threads:
            torch.set_num_threads(threads)
        weights = {"resnet18": torchvision.models.ResNet18_Weights.DEFAULT,
                   "resnet50": torchvision.models.ResNet50_Weights.DEFAULT}[name]
        model = getattr(torchvision.models, name)(weights=weights)
        model.fc = torch.nn.Identity()
        self.model = model.eval()
        self.torch = torch
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.name = name

    def __call__(self, tiles: np.ndarray, size: int = 224, batch: int = 32) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(tiles), batch):
                x = torch.from_numpy(np.ascontiguousarray(tiles[i:i + batch])).permute(0, 3, 1, 2).float() / 255
                x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", antialias=True)
                out.append(self.model((x - self.mean) / self.std).numpy())
        return np.concatenate(out).astype(np.float16) if out else np.zeros((0, 0), np.float16)


@contextmanager
def open_slide(item: dict, block_size: int = 2 ** 20):
    """Yield a TiffFile for a manifest item, guaranteeing temporary files are removed."""
    import fsspec
    if item["access"] == "tile-range":
        f = io.BufferedReader(HTTPRangeFile(item["url"]), buffer_size=256 * 1024)
        try:
            with tifffile.TiffFile(f) as tif:
                yield tif
        finally:
            f.close()
        return
    if item["url"].endswith(".isyntax"):
        raise NotImplementedError("iSyntax reader (libisyntax / Philips SDK) not installed yet")
    disk_guard(int(item["bytes_est"]))
    tmp = tempfile.NamedTemporaryFile(suffix=".tif", delete=False)
    try:
        with fsspec.open(item["url"], mode="rb", block_size=8 * 2 ** 20) as remote, \
                zipfile.ZipFile(remote) as zf, zf.open(item["member"]) as src:
            shutil.copyfileobj(src, tmp, length=8 * 2 ** 20)    # sequential decompress
        tmp.close()
        with tifffile.TiffFile(tmp.name) as tif:
            yield tif
    finally:
        tmp.close()
        Path(tmp.name).unlink(missing_ok=True)


def extract(items: list[dict], out_dir: str | Path, encoder: Encoder, k: int = 128,
            log=print) -> dict:
    """Resumable extraction: one .npy of (k, d) float16 features per slide plus an index."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.jsonl"
    done = set()
    if index_path.exists():
        done = {json.loads(l)["slide_id"] for l in index_path.read_text().splitlines() if l.strip()}
    stats = {"ok": 0, "skipped": len(done), "failed": 0}
    for item in items:
        sid = item["slide_id"]
        if sid in done:
            continue
        t0 = time.time()
        try:
            fetcher = ((lambda page, url=item["url"]: http_fetcher(url, page))
                       if item["access"] == "tile-range" else None)
            with open_slide(item) as tif:
                tiles, info = sample_tiles(tif, k, seed=_stable_hash(sid), fetcher=fetcher)
            feats = encoder(tiles)
            np.save(out_dir / f"{sid}.npy", feats)
            rec = {"slide_id": sid, "source": item["source"], "site": item["site"],
                   "label": item["label"], "encoder": encoder.name, "n_tiles": int(len(feats)),
                   "seconds": round(time.time() - t0, 1), **info}
            with open(index_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            stats["ok"] += 1
            log(f"OK {sid} {rec['n_tiles']} tiles {rec['seconds']}s")
        except Exception as e:  # noqa: BLE001 -- log and continue; resumable
            stats["failed"] += 1
            log(f"FAILED {sid}: {type(e).__name__}: {e}")
    return stats
