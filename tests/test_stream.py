import numpy as np
import pytest
import tifffile

from sitecert import workspace
from sitecert.data.stream import merge_ranges, sample_tiles, tissue_mask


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
