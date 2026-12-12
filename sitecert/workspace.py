"""Keep every byte SiteCert writes on the project drive, never on a nearly full system drive.

``activate()`` points temp files and model caches (Python ``tempfile``, PyTorch, Hugging Face,
pip, XDG) at ``<project>/.cache`` for the current process, before torch or timm load any
weights. ``disk_guard()`` refuses to start a download that would leave less than a reserve
free.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CACHE = PROJECT / ".cache"


class DiskSpaceError(RuntimeError):
    pass


def activate(cache: str | Path = CACHE) -> Path:
    cache = Path(cache)
    for sub in ("tmp", "torch", "huggingface", "pip", "xdg"):
        (cache / sub).mkdir(parents=True, exist_ok=True)
    env = {"TMP": cache / "tmp", "TEMP": cache / "tmp", "TMPDIR": cache / "tmp",
           "TORCH_HOME": cache / "torch", "HF_HOME": cache / "huggingface",
           "PIP_CACHE_DIR": cache / "pip", "XDG_CACHE_HOME": cache / "xdg"}
    for k, v in env.items():
        os.environ[k] = str(v)
    tempfile.tempdir = str(cache / "tmp")
    return cache


def free_bytes(path: str | Path = PROJECT) -> int:
    return shutil.disk_usage(path).free


def disk_guard(need_bytes: int, path: str | Path = PROJECT, reserve_gb: float = 20.0) -> None:
    """Raise if writing ``need_bytes`` at ``path`` would leave less than ``reserve_gb`` free."""
    free = free_bytes(path)
    if free - need_bytes < reserve_gb * 1e9:
        raise DiskSpaceError(f"need {need_bytes / 1e9:.1f} GB + {reserve_gb:.0f} GB reserve on "
                             f"{Path(path).anchor}, only {free / 1e9:.1f} GB free")
