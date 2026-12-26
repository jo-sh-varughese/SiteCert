"""Streamed tile sampling and feature extraction with bounded disk use.

Per slide: open (remotely, or from a single temporary file), build a tissue mask on a low
pyramid level, pick K tissue tiles deterministically on the TIFF tile grid of the level closest
to the target resolution, decode only those tiles, embed them with a frozen encoder, save the
features, and delete any temporary file. Peak disk use is one slide; slides are never kept.

Access modes (see ``sitecert.data.manifest``):
* ``tile-range``: TCGA ``.svs`` on GDC, read directly over HTTP range requests (no disk);
* ``tile-range`` also covers IMP ``.svs`` slides (INESC TEC nginx server, HTTP 206 verified);
* ``full-temp``: TissueNet ZIP members are stream-decompressed to one temporary file on the
  project drive; Glasgow ``.isyntax`` slides are downloaded to one temporary file and read with
  ``pyisyntax`` (libisyntax). A remote iSyntax open was tested and rejected: the header alone took
  181 s over range requests, against about 35 s to download a whole 95 MB slide.
"""
from __future__ import annotations

import io
import json
import re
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
OUT_PX = 224              # every patch is centre-cropped to 224 px = 112 um at 0.5 um/px


def center_crop(tiles: np.ndarray, size: int = OUT_PX) -> np.ndarray:
    """Crop (n, h, w, 3) patches to a common field of view. Stored tile sizes differ by scanner
    (Aperio 240 px, GT450 and iSyntax 256 px); left as is, the field of view would differ
    between sites and act as a spurious site signal in the drift audit."""
    h, w = tiles.shape[1:3]
    s = min(size, h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return tiles[:, y0:y0 + s, x0:x0 + s]


def physical_crop(tiles: np.ndarray, mpp: float, size: int = OUT_PX,
                  target_mpp: float = TARGET_MPP) -> np.ndarray:
    """Crop exactly ``size * target_mpp`` um (112 um) at the patches' effective resolution and
    resize to ``size`` px. Integer pooling leaves sites at 0.45-0.53 um/px (TissueNet S01 0.453,
    IMP 0.525), i.e. fields of view of 101-118 um; this removes that residual scale difference.
    Falls back to ``center_crop`` when the patch is smaller than the required field."""
    need = int(round(size * target_mpp / mpp))
    if len(tiles) == 0 or need > min(tiles.shape[1:3]) or need == size:
        return center_crop(tiles, size)
    from PIL import Image
    crop = center_crop(tiles, need)
    return np.stack([np.asarray(Image.fromarray(t).resize((size, size), Image.BILINEAR))
                     for t in crop])


MPP_RANGE = (0.05, 2.0)  # plausible base resolutions of a WSI scanner, um/px


def _base_mpp(tif: tifffile.TiffFile) -> float | None:
    """Base resolution from the file, or None when absent or implausible. TissueNet TIFFs, for
    example, carry a resolution tag that decodes to 1000 um/px; trusting it silently sampled
    TissueNet at full resolution (0.23 um/px) instead of 0.5 um/px."""
    desc = tif.pages[0].description or ""
    m = re.search(r"MPP\s*=\s*([0-9.]+)", desc)          # Aperio .svs
    val = float(m.group(1)) if m else None
    if val is None:
        tag = tif.pages[0].tags.get("XResolution")
        unit = tif.pages[0].tags.get("ResolutionUnit")
        if tag and unit and unit.value in (2, 3):         # pixels per inch / centimetre
            num, den = tag.value
            if num:
                val = (2.54e4 if unit.value == 2 else 1e4) * den / num
    return val if val is not None and MPP_RANGE[0] <= val <= MPP_RANGE[1] else None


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
            if r.status_code in (200, 206) and len(r.content) >= end - start + 1:
                return r.content[: end - start + 1]
        except (requests.ConnectionError, requests.Timeout,
                requests.exceptions.ChunkedEncodingError):   # a body cut short mid-transfer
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
                 min_tissue: float = 0.5, fetcher=None, base_mpp: float | None = None
                 ) -> tuple[np.ndarray, dict]:
    """Return up to ``k`` tissue patches (k, t, t, 3) at about ``target_mpp``.

    ``base_mpp`` (from the release metadata) overrides the file's own resolution tag; without
    either, the slide is rejected rather than sampled at an unknown scale.

    The pyramid level at or just finer than the target is used. When it is finer by a factor
    f >= 2 (e.g. 40x pages, 20x target), blocks of f x f stored tiles are stitched and
    mean-pooled by f, so every site is sampled at the same physical resolution.
    """
    levels = _levels(tif)
    file_mpp = _base_mpp(tif)
    base = base_mpp or file_mpp
    if base is None:
        raise ValueError("slide resolution unknown or implausible; pass base_mpp from metadata")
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
    tiles = physical_crop(tiles, mpps[lvl] * f)
    info = {"level": lvl, "level_mpp": round(mpps[lvl], 4), "pool": f,
            "effective_mpp": round(mpps[lvl] * f, 4), "base_mpp": round(base, 4),
            "mpp_source": "metadata" if base_mpp else "file",
            "tile_px": [page.tilelength, page.tilewidth], "out_px": int(tiles.shape[1]),
            "tissue_blocks": len(cand),
            "sampled": len(pick), "bytes_fetched": int(sum(len(b) for b in raw)),
            "requests": getattr(fetch, "requests", None)}
    return tiles, info


LUNIT_URL = ("https://github.com/lunit-io/benchmark-ssl-pathology/releases/download/"
             "pretrained-weights/bt_rn50_ep200.torch")
ENCODERS = ("resnet18", "resnet50", "lunit_bt_rn50", "phikon")


class _CLSToken:
    """Wrap a Hugging Face ViT so that calling it returns the CLS embedding."""

    def __init__(self, vit):
        self.vit = vit

    def __call__(self, x):
        return self.vit(pixel_values=x).last_hidden_state[:, 0]


class Encoder:
    """Frozen tile encoder returning one float16 vector per tile.

    * ``resnet18`` / ``resnet50``: ImageNet torchvision weights, global average pooling;
    * ``lunit_bt_rn50``: ResNet-50 pretrained with Barlow Twins on 19M TCGA patches (Kang et al.,
      CVPR 2023), same compute as ``resnet50``, pathology normalisation constants;
    * ``phikon``: ViT-B/16 pretrained with iBOT on 40M TCGA tiles (Filiot et al., 2023), CLS token.
    The pathology encoders saw TCGA tiles without labels during pretraining; TCGA-CESC results
    are flagged for this possible familiarity effect.
    """

    def __init__(self, name: str = "resnet50", threads: int | None = None):
        import torch
        import torchvision
        if threads:
            torch.set_num_threads(threads)
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        if name in ("resnet18", "resnet50"):
            weights = {"resnet18": torchvision.models.ResNet18_Weights.DEFAULT,
                       "resnet50": torchvision.models.ResNet50_Weights.DEFAULT}[name]
            model = getattr(torchvision.models, name)(weights=weights)
            model.fc = torch.nn.Identity()
        elif name == "lunit_bt_rn50":
            model = torchvision.models.resnet50(weights=None)
            model.fc = torch.nn.Identity()
            state = torch.hub.load_state_dict_from_url(LUNIT_URL, map_location="cpu", progress=False)
            missing, unexpected = model.load_state_dict(state, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"Lunit weights mismatch: {missing[:3]} {unexpected[:3]}")
            mean, std = [0.70322989, 0.53606487, 0.66096631], [0.21716536, 0.26081574, 0.20723464]
        elif name == "phikon":
            from transformers import ViTModel
            model = ViTModel.from_pretrained("owkin/phikon", add_pooling_layer=False)
        else:
            raise ValueError(f"unknown encoder {name!r}; choose from {ENCODERS}")
        self.model = model.eval()
        if name == "phikon":
            self.model = _CLSToken(model)
        self.torch = torch
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)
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


def sample_tiles_isyntax(slide, k: int, seed: int, target_mpp: float = TARGET_MPP,
                         tile: int = 256, min_tissue: float = 0.5) -> tuple[np.ndarray, dict]:
    """``sample_tiles`` for an open ``isyntax.ISyntax``: tissue mask on the smallest level at
    least 512 px wide, ``k`` deterministic tissue blocks of ``tile`` px on the level closest to
    ``target_mpp`` (Glasgow level 1 is natively 0.50 um/px, so no pooling is needed)."""
    levels = list(slide.wsi.levels)
    lvl = min(range(len(levels)), key=lambda i: abs(levels[i].mpp_x - target_mpp))
    page = levels[lvl]
    thumb = max(i for i, lv in enumerate(levels) if lv.width >= 512 or i == 0)
    tl = levels[thumb]
    mask = tissue_mask(slide.read_region(0, 0, tl.width, tl.height, level=thumb))
    scale = 2 ** (thumb - lvl)                       # thumbnail px -> target-level px
    ny, nx = page.height // tile, page.width // tile
    cand = []
    for yb in range(ny):
        row = mask[yb * tile // scale:(yb + 1) * tile // scale + 1]
        for xb in range(nx):
            cell = row[:, xb * tile // scale:(xb + 1) * tile // scale + 1]
            if cell.size and cell.mean() >= min_tissue:
                cand.append((yb, xb))
    rng = np.random.default_rng(seed)
    pick = [cand[i] for i in sorted(rng.permutation(len(cand))[:k].tolist())]
    tiles = [np.asarray(slide.read_region(xb * tile, yb * tile, tile, tile, level=lvl))[..., :3]
             for yb, xb in pick]
    out = center_crop(np.stack(tiles) if tiles else np.zeros((0, tile, tile, 3), np.uint8))
    info = {"level": lvl, "level_mpp": float(page.mpp_x), "pool": 1,
            "effective_mpp": float(page.mpp_x), "base_mpp": float(levels[0].mpp_x),
            "tile_px": [tile, tile], "out_px": int(out.shape[1]), "tissue_blocks": len(cand),
            "sampled": len(pick),
            "bytes_fetched": None, "requests": None}
    return out, info


def _download(url: str, dst, chunk: int = 8 * 2 ** 20, max_stalls: int = 6) -> int:
    """Stream ``url`` into the open file ``dst``, resuming with range requests after dropped
    connections (EBI drops roughly every 25-30 MB). Only consecutive attempts that make no
    progress count towards ``max_stalls``; the final size is checked against the server's."""
    done, total, stalls = 0, None, 0
    while total is None or done < total:
        before = done
        try:
            with _session().get(url, headers={"Range": f"bytes={done}-"}, stream=True,
                                timeout=120) as r:
                if r.status_code == 200 and done:
                    raise IOError("server ignored the range request")
                r.raise_for_status()
                cr = r.headers.get("Content-Range")
                total = int(cr.split("/")[-1]) if cr else int(r.headers.get("Content-Length", 0)) or None
                for b in r.iter_content(chunk):
                    dst.write(b)
                    done += len(b)
            if total is None:
                return done
        except Exception:  # noqa: BLE001 -- resume from the last byte received
            pass
        stalls = 0 if done > before else stalls + 1
        if stalls >= max_stalls:
            raise IOError(f"download stalled at {done} bytes after {max_stalls} attempts: {url}")
        if done < (total or done + 1):
            time.sleep(min(2 ** stalls, 30))
    return done


def _download_zip_member(url: str, member: str, dst, chunk: int = 8 * 2 ** 20) -> int:
    """Inflate one DEFLATE member of a remote ZIP into ``dst``. The compressed bytes are fetched
    with resumable range requests (a dropped connection costs one retry, not the whole member),
    and the CRC is checked after decompression."""
    import struct
    import zlib

    import fsspec
    with fsspec.open(url, mode="rb", block_size=2 ** 20) as remote, zipfile.ZipFile(remote) as zf:
        info = zf.getinfo(member)
        remote.seek(info.header_offset)
        head = remote.read(30)
    if head[:4] != b"PK":
        raise ValueError("bad local file header")
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    start = info.header_offset + 30 + name_len + extra_len
    end = start + info.compress_size - 1
    if info.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED):
        raise ValueError(f"unsupported compression {info.compress_type}")
    inflate = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
    pos, crc, written, stalls = start, 0, 0, 0
    while pos <= end:
        before = pos
        try:
            with _session().get(url, headers={"Range": f"bytes={pos}-{end}"}, stream=True,
                                timeout=120) as r:
                if r.status_code != 206:
                    raise IOError(f"HTTP {r.status_code}")
                for b in r.iter_content(chunk):
                    pos += len(b)
                    out = inflate.decompress(b) if inflate else b
                    crc = zlib.crc32(out, crc)
                    written += len(out)
                    dst.write(out)
        except Exception:  # noqa: BLE001 -- resume from the last byte received
            pass
        stalls = 0 if pos > before else stalls + 1
        if stalls >= 6:
            raise IOError(f"member download stalled at byte {pos - start}: {member}")
        if pos <= end:
            time.sleep(min(2 ** stalls, 30))
    if inflate:
        tail = inflate.flush()
        crc = zlib.crc32(tail, crc)
        written += len(tail)
        dst.write(tail)
    if crc != info.CRC or written != info.file_size:
        raise IOError(f"{member}: CRC or size mismatch after download")
    return written


@contextmanager
def open_slide(item: dict, block_size: int = 2 ** 20):
    """Yield an open slide for a manifest item (``tifffile.TiffFile`` or ``isyntax.ISyntax``),
    guaranteeing that temporary files are removed."""
    if item["access"] == "tile-range":
        f = io.BufferedReader(HTTPRangeFile(item["url"]), buffer_size=256 * 1024)
        try:
            with tifffile.TiffFile(f) as tif:
                yield tif
        finally:
            f.close()
        return
    disk_guard(int(item["bytes_est"]))
    is_isyntax = item["url"].endswith(".isyntax")
    tmp = tempfile.NamedTemporaryFile(suffix=".isyntax" if is_isyntax else ".tif", delete=False)
    try:
        if is_isyntax:
            _download(item["url"], tmp)
            tmp.close()
            import isyntax
            with isyntax.ISyntax.open(tmp.name) as slide:
                yield slide
            return
        _download_zip_member(item["url"], item["member"], tmp)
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
            with open_slide(item) as slide:
                if isinstance(slide, tifffile.TiffFile):
                    tiles, info = sample_tiles(slide, k, seed=_stable_hash(sid), fetcher=fetcher,
                                               base_mpp=float(item.get("mpp") or 0) or None)
                else:
                    tiles, info = sample_tiles_isyntax(slide, k, seed=_stable_hash(sid))
            t_io = time.time() - t0
            feats = encoder(tiles)
            np.save(out_dir / f"{sid}.npy", feats)
            rec = {"slide_id": sid, "source": item["source"], "site": item["site"],
                   "subsite": item.get("subsite", ""), "label": item["label"],
                   "encoder": encoder.name, "n_tiles": int(len(feats)),
                   "seconds": round(time.time() - t0, 1), "io_seconds": round(t_io, 1), **info}
            with open(index_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            stats["ok"] += 1
            log(f"OK {sid} {rec['n_tiles']} tiles {rec['seconds']}s")
        except Exception as e:  # noqa: BLE001 -- log and continue; resumable
            stats["failed"] += 1
            log(f"FAILED {sid}: {type(e).__name__}: {e}")
    return stats


def fetch(items: list[dict], tile_dir: str | Path, k: int = 64, log=print) -> dict:
    """Resumable tile fetch: one uint8 array (k, 224, 224, 3) per slide under
    ``tile_dir/<source>/`` plus ``index.jsonl``. Tiles are cached so that encoders can be
    swapped and stress perturbations applied without re-downloading any slide."""
    tile_dir = Path(tile_dir)
    tile_dir.mkdir(parents=True, exist_ok=True)
    index_path = tile_dir / "index.jsonl"
    done = set()
    if index_path.exists():
        done = {json.loads(l)["slide_id"] for l in index_path.read_text().splitlines() if l.strip()}
    stats = {"ok": 0, "skipped": 0, "failed": 0}
    for item in items:
        sid = item["slide_id"]
        if sid in done:
            stats["skipped"] += 1
            continue
        t0 = time.time()
        try:
            fetcher = ((lambda page, url=item["url"]: http_fetcher(url, page))
                       if item["access"] == "tile-range" else None)
            with open_slide(item) as slide:
                t_open = time.time() - t0
                if isinstance(slide, tifffile.TiffFile):
                    tiles, info = sample_tiles(slide, k, seed=_stable_hash(sid), fetcher=fetcher,
                                               base_mpp=float(item.get("mpp") or 0) or None)
                else:
                    tiles, info = sample_tiles_isyntax(slide, k, seed=_stable_hash(sid))
            (tile_dir / item["source"]).mkdir(exist_ok=True)
            np.save(tile_dir / item["source"] / f"{sid}.npy", tiles)
            rec = {"slide_id": sid, "source": item["source"], "site": item["site"],
                   "subsite": item.get("subsite", ""), "label": item["label"],
                   "n_tiles": int(len(tiles)), "seconds": round(time.time() - t0, 1),
                   "open_seconds": round(t_open, 1), "bytes_est": int(item["bytes_est"]), **info}
            with open(index_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            stats["ok"] += 1
            log(f"OK {sid} {rec['n_tiles']} tiles {rec['seconds']}s")
        except Exception as e:  # noqa: BLE001 -- log and continue; resumable
            stats["failed"] += 1
            log(f"FAILED {sid}: {type(e).__name__}: {e}")
    return stats


def encode_cache(tile_dir: str | Path, out_dir: str | Path, encoder: Encoder,
                 transform=None, log=print) -> int:
    """Encode every cached slide in ``tile_dir`` into ``out_dir`` (float16 (k, d) per slide);
    ``transform(tiles, seed)`` optionally perturbs tiles first (stress test)."""
    tile_dir, out_dir = Path(tile_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(l) for l in (tile_dir / "index.jsonl").read_text().splitlines() if l.strip()]
    n, n_tiles, busy = 0, 0, 0.0
    for r in recs:
        dst = out_dir / f"{r['slide_id']}.npy"
        if dst.exists():
            continue
        tiles = np.load(tile_dir / r["source"] / f"{r['slide_id']}.npy")
        if transform is not None:
            tiles = transform(tiles, _stable_hash(r["slide_id"]))
        t0 = time.perf_counter()
        emb = encoder(tiles)
        busy += time.perf_counter() - t0
        np.save(dst, emb)
        n, n_tiles = n + 1, n_tiles + len(tiles)
    (out_dir / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    meta_path = out_dir / "encoder.json"
    timing = json.loads(meta_path.read_text()).get("timing", []) if meta_path.exists() else []
    if n:   # one entry per run, so resumed runs keep the earlier timings
        timing.append({"slides": n, "tiles": n_tiles, "seconds": round(busy, 1),
                       "s_per_tile": round(busy / n_tiles, 4)})
    meta_path.write_text(json.dumps({"encoder": encoder.name,
                                     "transform": getattr(transform, "__name__", None),
                                     "timing": timing}, indent=1))
    log(f"encoded {n} slides with {encoder.name} -> {out_dir}"
        + (f" ({busy / n_tiles:.4f} s/tile)" if n else ""))
    return n
