import json

import numpy as np

from sitecert.data.qc import QCSpec, load_keep, run, slide_qc, tile_qc
from sitecert.data.stress import blur


def _he(n, seed=0):
    """Textured pink/purple tissue-like patches (H&E hues, high local contrast)."""
    rng = np.random.default_rng(seed)
    t = np.empty((n, 64, 64, 3), np.uint8)
    t[..., 0] = rng.integers(120, 230, (n, 64, 64))
    t[..., 1] = rng.integers(40, 120, (n, 64, 64))
    t[..., 2] = rng.integers(140, 220, (n, 64, 64))
    return t


def test_flags_blank_pen_and_blur_but_keeps_tissue():
    t = _he(4)
    t[1] = 245                                       # background
    t[2, :, :32] = (30, 160, 90)                     # green marker over half the tile
    t[3] = blur(t[3:4], 3.0)[0]                      # defocused
    q = tile_qc(t)
    assert q["keep"].tolist() == [True, False, False, False]
    assert q["blank"][1] and not q["blur"][1]        # a blank tile is counted once
    assert q["inked"][2] and q["blur"][3]


def test_haematoxylin_purple_is_not_ink():
    t = np.empty((1, 64, 64, 3), np.uint8)
    rng = np.random.default_rng(1)
    t[..., 0] = rng.integers(70, 110, (1, 64, 64))   # hue ~ 250-260 deg, saturation ~ 0.5
    t[..., 1] = rng.integers(50, 70, (1, 64, 64))
    t[..., 2] = rng.integers(140, 170, (1, 64, 64))
    assert tile_qc(t)["pen"][0] < 0.03


def test_slide_exclusion_reasons():
    rec = {"slide_id": "s", "source": "x", "site": "A", "label": "normal", "tissue_blocks": 40}
    r = slide_qc(rec, _he(40), QCSpec(k=64, min_keep=32))
    assert r["excluded"] and any("tissue_blocks" in m for m in r["reasons"])
    t = _he(64)
    t[:40] = 245
    r = slide_qc({**rec, "tissue_blocks": 500}, t)
    assert r["excluded"] and r["n_keep"] == 24 and r["reasons"] == ["kept 24 < 32 tiles"]


def test_run_is_resumable(tmp_path):
    (tmp_path / "x").mkdir()
    recs = []
    for i in range(3):
        np.save(tmp_path / "x" / f"s{i}.npy", _he(64, seed=i))
        recs.append({"slide_id": f"s{i}", "source": "x", "site": "A", "label": "normal",
                     "tissue_blocks": 100})
    (tmp_path / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs[:2]))
    assert len(run(tmp_path, log=lambda m: None)) == 2
    (tmp_path / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    rows = run(tmp_path, log=lambda m: None)
    assert len(rows) == 3 and len((tmp_path / "qc.jsonl").read_text().splitlines()) == 3
    assert set(load_keep(tmp_path)) == {"s0", "s1", "s2"}
    assert load_keep(tmp_path, QCSpec(min_keep=10)) == {}     # keyed by spec
