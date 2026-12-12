import io
import zipfile

import numpy as np
import pytest
import tifffile

from sitecert.data.remote import ByteWindow, member_window


def _zip_with_tiff(tmp_path, compress):
    img = (np.arange(64 * 64 * 3) % 251).astype(np.uint8).reshape(64, 64, 3)
    buf = io.BytesIO()
    tifffile.imwrite(buf, img, tile=(32, 32))
    path = tmp_path / "slides.zip"
    with zipfile.ZipFile(path, "w", compression=compress) as zf:
        zf.writestr("images/a.tif", buf.getvalue())
    return path, img


def test_member_window_reads_stored_tiff(tmp_path):
    path, img = _zip_with_tiff(tmp_path, zipfile.ZIP_STORED)
    with open(path, "rb") as f, zipfile.ZipFile(f) as zf:
        w = member_window(f, zf, "images/a.tif")
        with tifffile.TiffFile(io.BufferedReader(w)) as tif:
            np.testing.assert_array_equal(tif.asarray(), img)


def test_member_window_rejects_deflated_member(tmp_path):
    path, _ = _zip_with_tiff(tmp_path, zipfile.ZIP_DEFLATED)
    with open(path, "rb") as f, zipfile.ZipFile(f) as zf:
        with pytest.raises(ValueError, match="compressed"):
            member_window(f, zf, "images/a.tif")


def test_byte_window_seek_and_bounds():
    w = ByteWindow(io.BytesIO(b"0123456789"), offset=2, size=5)
    assert w.read(3) == b"234"
    w.seek(-1, 2)
    assert w.read(10) == b"6"
    assert w.read(1) == b""
