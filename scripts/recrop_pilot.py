"""Bring the Week 2 pilot tiles to the exact 112 um field of view (one-off migration).

The pilot was fetched before ``physical_crop`` existed, so its 224 px tiles were centre crops at
the slide's effective resolution (IMP 0.525, TCGA 0.505, Glasgow 0.500, TissueNet S01 0.453
um/px). Where the stored crop is wider than 112 um it is re-cropped and resized exactly as the
current sampler does; where it is narrower (TissueNet S01) the field cannot be recovered and the
slide is marked for exclusion from the audit. The tile index is not rewritten (fetch jobs append
to it concurrently); the outcome is recorded in ``data/tiles/fov.json``.

    python scripts/recrop_pilot.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from sitecert.data.stream import OUT_PX, TARGET_MPP, physical_crop  # noqa: E402

TILES = ROOT / "data" / "tiles"
PILOT = ROOT / "data" / "features" / "week2_lunit_bt_rn50" / "index.jsonl"


def main() -> None:
    out = TILES / "fov.json"
    state = json.loads(out.read_text()) if out.exists() else {}
    pilot = [json.loads(l) for l in PILOT.read_text().splitlines() if l.strip()]
    for r in pilot:
        sid, mpp = r["slide_id"], float(r["effective_mpp"])
        if sid in state:
            continue
        need = int(round(OUT_PX * TARGET_MPP / mpp))
        if need == OUT_PX:
            state[sid] = {"action": "unchanged", "effective_mpp": mpp, "fov_um": round(OUT_PX * mpp, 1)}
        elif need < OUT_PX:
            path = TILES / r["source"] / f"{sid}.npy"
            np.save(path, physical_crop(np.load(path), mpp))
            state[sid] = {"action": "recropped", "effective_mpp": mpp, "crop_px": need,
                          "fov_um": round(need * mpp, 1)}
        else:
            state[sid] = {"action": "exclude", "effective_mpp": mpp, "fov_um": round(OUT_PX * mpp, 1),
                          "reason": f"stored field {OUT_PX * mpp:.0f} um < 112 um; re-fetch needed"}
        out.write_text(json.dumps(state, indent=1))
    acts = [v["action"] for v in state.values()]
    print({a: acts.count(a) for a in set(acts)})


if __name__ == "__main__":
    main()
