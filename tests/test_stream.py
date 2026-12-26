import numpy as np
import pytest
import tifffile

from sitecert import workspace
from sitecert.data.stream import center_crop, merge_ranges, physical_crop, sample_tiles, tissue_mask


def test_merge_ranges_respects_gap_and_span():
    assert merge_ranges([(0, 9), (12, 20), (5000, 5010)], max_gap=10) == [(0, 20), (5000, 5010)]
    assert merge_ranges([(0, 9), (10, 19)], max_gap=10, max_span=15) == [(0, 9), (10, 19)]


def test_tissue_mask_ignores_white_and_grey():
    img = np.full((4, 4, 3), 245, np.uint8)
    img[0, 0] = (180, 90, 160)          # pink H&E
    img[1, 1] = (120, 120, 120)         # grey artefact
    m = tissue_mask(img)
    assert m[0, 0] and not m[1, 1] and m.sum() == 1


@pytest.mark.parametrize("factors, expected_pool", [((2, 4, 8), 1), ((4, 16), 2)])
def test_sample_tiles_reaches_target_resolution(tmp_path, factors, expected_pool):
    """A 2x level is used directly; a 1x/4x pyramid (as in TCGA .svs) is pooled 2x2."""
    rng = np.random.default_rng(0)
    img = np.full((2048, 2048, 3), 245, np.uint8)
    img[:, :1024] = rng.integers(60, 200, (2048, 1024, 3)).astype(np.uint8)
    img[:, :1024, 1] //= 2                    # coloured tissue on the left half
    path = tmp_path / "slide.tif"
    with tifffile.TiffWriter(path) as tw:      # base 0.25 um/px
        tw.write(img, tile=(128, 128), subifds=len(factors), resolution=(4e4, 4e4), resolutionunit=3)
        for f in factors:
            tw.write(img[::f, ::f], tile=(128, 128), subfiletype=1)
    with tifffile.TiffFile(path) as tif:
        tiles, info = sample_tiles(tif, k=6, seed=1)
    assert info["pool"] == expected_pool and abs(info["effective_mpp"] - 0.5) < 1e-6
    assert tiles.shape == (6, 128, 128, 3)
    assert tissue_mask(tiles).mean() > 0.5


def test_disk_guard_and_workspace(tmp_path, monkeypatch):
    cache = workspace.activate(tmp_path / "cache")
    import tempfile
    assert tempfile.gettempdir().startswith(str(cache))
    with pytest.raises(workspace.DiskSpaceError):
        workspace.disk_guard(10 ** 18, path=tmp_path)


def test_center_crop_gives_one_field_of_view_across_scanners():
    aperio, gt450 = np.zeros((2, 240, 240, 3), np.uint8), np.zeros((2, 256, 256, 3), np.uint8)
    gt450[:, 16:240, 16:240] = 1
    assert center_crop(aperio).shape == center_crop(gt450).shape == (2, 224, 224, 3)
    assert center_crop(gt450).all()                     # the crop is centred
    assert center_crop(np.zeros((1, 128, 128, 3), np.uint8)).shape == (1, 128, 128, 3)


def test_zip_member_download_resumes_after_a_dropped_connection(tmp_path, monkeypatch):
    import zipfile

    from sitecert.data import stream
    payload = np.random.default_rng(0).integers(0, 255, 300_000).astype(np.uint8).tobytes() * 3
    zpath = tmp_path / "images.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("images/a.tif", payload)
    blob = zpath.read_bytes()
    calls = []

    class Resp:
        def __init__(self, start, end, drop):
            self.status_code, self.data, self.drop = 206, blob[start:end + 1], drop

        def iter_content(self, n):
            for i in range(0, len(self.data), 50_000):
                if self.drop and i >= 100_000:
                    raise ConnectionError("dropped")
                yield self.data[i:i + 50_000]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class Session:
        def get(self, url, headers, stream, timeout):
            a, b = headers["Range"][6:].split("-")
            calls.append(int(a))
            return Resp(int(a), int(b), drop=len(calls) == 1)

    monkeypatch.setattr(stream, "_session", Session)
    monkeypatch.setattr(stream.time, "sleep", lambda s: None)
    out = tmp_path / "a.tif"
    with open(out, "wb") as f:
        n = stream._download_zip_member(str(zpath), "images/a.tif", f)
    assert n == len(payload) and out.read_bytes() == payload
    assert len(calls) == 2 and calls[1] == calls[0] + 100_000     # resumed, not restarted


def test_implausible_resolution_tag_is_rejected_unless_metadata_given(tmp_path):
    """TissueNet regression: a tag decoding to 1000 um/px must not be trusted."""
    rng = np.random.default_rng(0)
    img = np.full((1024, 1024, 3), 245, np.uint8)
    img[:, :512] = rng.integers(60, 200, (1024, 512, 3)).astype(np.uint8)
    img[:, :512, 1] //= 2
    path = tmp_path / "tn.tif"
    with tifffile.TiffWriter(path) as tw:          # 10 px/cm -> 1000 um/px
        tw.write(img, tile=(128, 128), subifds=1, resolution=(10, 10), resolutionunit=3)
        tw.write(img[::4, ::4], tile=(128, 128), subfiletype=1)
    with tifffile.TiffFile(path) as tif:
        with pytest.raises(ValueError, match="resolution"):
            sample_tiles(tif, k=2, seed=0)
        tiles, info = sample_tiles(tif, k=2, seed=0, base_mpp=0.25)
    assert info["pool"] == 2 and info["effective_mpp"] == 0.5 and info["mpp_source"] == "metadata"


def test_physical_crop_gives_112_um_at_any_effective_resolution():
    tiles = np.zeros((1, 256, 256, 3), np.uint8)
    tiles[:, 128 - 107:128 + 106, 128 - 107:128 + 106] = 255   # 213 px = 112 um at 0.525
    out = physical_crop(tiles, 0.525)
    assert out.shape == (1, 224, 224, 3) and out.min() > 200  # only the 112 um field remains
    assert physical_crop(tiles, 0.5).shape == (1, 224, 224, 3)


def test_range_read_retries_truncated_and_chunked_bodies(monkeypatch):
    import requests

    from sitecert.data import stream
    monkeypatch.setattr(stream.time, "sleep", lambda s: None)
    calls = []

    class Resp:
        def __init__(self, body):
            self.status_code, self.content = 206, body

    class Session:
        def get(self, url, headers, timeout):
            calls.append(1)
            if len(calls) == 1:
                raise requests.exceptions.ChunkedEncodingError("Connection broken: IncompleteRead")
            return Resp(b"abc" if len(calls) == 2 else b"abcdefghij")
    assert stream._get_range(Session(), "u", 0, 9) == b"abcdefghij"
    assert len(calls) == 3          # chunked error, then a short body, then the full range
