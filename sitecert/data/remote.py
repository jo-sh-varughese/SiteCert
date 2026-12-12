"""Read pyramidal TIFF slides directly from remote archives via HTTP range requests.

Raw slides are never written to disk: the ZIP central directory is read remotely, a stored
(uncompressed) member is exposed as a seekable byte window, and tifffile reads only the pyramid
levels or tiles that are requested. This is the storage fallback for the ~2 TB cervical cohorts.
"""
from __future__ import annotations

import io
import struct
import zipfile

import fsspec


class ByteWindow(io.RawIOBase):
    """Seekable read-only view of bytes [offset, offset + size) of another seekable file."""

    def __init__(self, f, offset: int, size: int):
        self.f, self.offset, self.size, self.pos = f, offset, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, pos: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = max(0, min(self.size, base + pos))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        self.f.seek(self.offset + self.pos)
        data = self.f.read(n)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def open_remote_zip(url: str, block_size: int = 2 ** 20):
    """Open a remote ZIP; returns (http_file, ZipFile). Only the central directory is fetched."""
    f = fsspec.open(url, mode="rb", block_size=block_size).open()
    return f, zipfile.ZipFile(f)


def member_window(f, zf: zipfile.ZipFile, name: str) -> ByteWindow:
    """Byte window over a *stored* member's data (TIFF tiles are already JPEG-compressed)."""
    info = zf.getinfo(name)
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{name} is compressed (type {info.compress_type}); random access impossible")
    f.seek(info.header_offset)
    header = f.read(30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError("bad local file header")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    return ByteWindow(f, info.header_offset + 30 + name_len + extra_len, info.file_size)
