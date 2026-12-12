from pathlib import Path

import pytest

from sitecert.data.manifest import build

META = Path(__file__).resolve().parents[1] / "data" / "meta"
pytestmark = pytest.mark.skipif(not (META / "tcga_cesc_files.json").exists(),
                                reason="data/meta not populated")


@pytest.mark.parametrize("budget, kw", [(650, {}), (420, {"min_s11": 80}), (250, {"include_s11": False})])
def test_budget_is_a_hard_cap(budget, kw):
    items, summary = build(budget, meta_root=META, **kw)
    assert summary["TOTAL"]["GB"] <= budget
    assert summary["tcga_cesc"]["access"] == "tile-range"


def test_minimum_viable_budget_is_enforced():
    with pytest.raises(ValueError, match="minimum viable"):
        build(150, meta_root=META)


def test_s11_sample_is_class_stratified():
    items, _ = build(650, meta_root=META)
    s11 = [i.label for i in items if i.site == "S11"]
    shares = {c: s11.count(c) / len(s11) for c in set(s11)}
    assert set(shares) == {"0", "1", "2", "3"}
    assert abs(shares["0"] - 154 / 501) < 0.05      # site class mix is preserved
