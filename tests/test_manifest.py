from pathlib import Path

import pytest

from sitecert.data.manifest import build

META = Path(__file__).resolve().parents[1] / "data" / "meta"
pytestmark = pytest.mark.skipif(
    not ((META / "tcga_cesc_files.json").exists() and (META / "imp" / "labels.csv").exists()),
    reason="data/meta not populated (IMP metadata is fetched locally, see docs/datasets.md)")


@pytest.mark.parametrize("budget, kw", [(650, {}), (430, {"min_s11": 80}), (260, {"include_s11": False})])
def test_budget_is_a_hard_cap(budget, kw):
    items, summary = build(budget, meta_root=META, **kw)
    assert summary["TOTAL"]["GB"] <= budget
    assert summary["tcga_cesc"]["access"] == "tile-range"
    assert summary["imp"]["access"] == "tile-range" and summary["imp"]["slides"] == 534


def test_minimum_viable_budget_is_enforced():
    with pytest.raises(ValueError, match="minimum viable"):
        build(150, meta_root=META)


def test_s11_sample_is_class_stratified():
    items, _ = build(650, meta_root=META)
    s11 = [i.label for i in items if i.site == "S11"]
    shares = {c: s11.count(c) / len(s11) for c in set(s11)}
    assert set(shares) == {"normal", "LSIL", "HSIL", "cancer"}
    assert abs(shares["normal"] - 154 / 501) < 0.05      # site class mix is preserved


def test_glasgow_sample_balances_staining_sites():
    items, _ = build(650, meta_root=META)
    gla = [i for i in items if i.source == "glasgow"]
    per_site = {}
    for i in gla:
        per_site[i.subsite] = per_site.get(i.subsite, 0) + 1
    assert len(per_site) == 8 and max(per_site.values()) <= 1.2 * min(per_site.values())
