from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from sitecert.calibration.metrics import TISSUENET_COST, bayes_decision, cost_score
from sitecert.data.cervical import (Slide, load_all, load_imp, patient_split, site_table)
from sitecert.data.stream import sample_tiles_isyntax, tissue_mask

META = Path(__file__).resolve().parents[1] / "data" / "meta"
needs_meta = pytest.mark.skipif(
    not ((META / "glasgow" / "cervical_annotation_categories.xlsx").exists()
         and (META / "imp" / "labels.csv").exists()),
    reason="data/meta not populated (IMP metadata is fetched locally, see docs/datasets.md)")


@pytest.fixture(scope="module")
def slides():
    if not (META / "imp" / "labels.csv").exists():
        pytest.skip("IMP metadata not fetched")
    return load_all(META)


@needs_meta
def test_cohort_sizes_and_harmonised_labels(slides):
    by = Counter(s.cohort for s in slides)
    assert by == {"glasgow": 2539, "tissuenet": 759, "imp": 600, "tcga_cesc": 279}
    assert {s.label for s in slides} <= {"normal", "LSIL", "HSIL", "cancer", None}
    imp = Counter(s.label for s in slides if s.cohort == "imp")
    assert imp[None] == 66 and imp["cancer"] == 0          # non-representative excluded; no cancer
    assert all(s.label == "cancer" for s in slides if s.cohort == "tcga_cesc")


@needs_meta
def test_glasgow_cgin_is_a_precursor_by_default(slides):
    cgin = [s for s in slides if s.raw_label == "malignant/cgin"]
    assert len(cgin) == 92 and all(s.label == "HSIL" for s in cgin)
    alt = load_all(META, glasgow_cgin="cancer")
    assert sum(s.label == "cancer" for s in alt if s.cohort == "glasgow") == 434 + 92


@needs_meta
def test_glasgow_staining_sites_and_tcga_institutions(slides):
    gla = [s for s in slides if s.cohort == "glasgow"]
    assert {s.meta["staining_site"] for s in gla} == set(range(1, 9))
    rows = {r["site"]: r for r in site_table(slides) if r["cohort"] == "tcga_cesc"}
    assert rows["VS"]["institution"] == "Barretos Cancer Hospital" and rows["VS"]["slides"] == 54
    assert rows["C5"]["institution"] == "Medical College of Wisconsin" and rows["C5"]["slides"] == 62


@needs_meta
def test_patient_split_keeps_patients_together_and_is_stable(slides):
    sp = patient_split(slides, seed=0)
    groups = defaultdict(set)
    for s in slides:
        groups[(s.cohort, s.patient_id)].add(sp[s.slide_id])
    assert all(len(v) == 1 for v in groups.values())        # no patient crosses splits
    tcga = [s for s in slides if s.cohort == "tcga_cesc"]
    assert any(len([t for t in tcga if t.patient_id == p]) > 1 for p in {t.patient_id for t in tcga})
    assert sp == patient_split(slides, seed=0)
    labeled = [s for s in slides if s.label is not None]
    frac = Counter(sp[s.slide_id] for s in labeled)
    assert abs(frac["train"] / len(labeled) - 0.6) < 0.03
    # adding unrelated slides never moves existing patients
    extra = [Slide("imp", "PRT", f"x{i}", f"x{i}", "LSIL", "1", "tile-range", "u") for i in range(50)]
    sp2 = patient_split(slides + extra, seed=0)
    assert sum(sp2[s.slide_id] != sp[s.slide_id] for s in slides if s.cohort != "imp") == 0


def test_imp_loader_parses_sizes(tmp_path):
    (tmp_path / "labels.csv").write_text("slide_name,slide_label\ncervix_000,3\ncervix_001,2\n")
    (tmp_path / "idx.html").write_text('<a href="cervix_001.svs">cervix_001.svs</a>   09-Nov-2023 07:34   1348374083\n')
    out = load_imp(tmp_path / "labels.csv", tmp_path / "idx.html")
    assert [s.label for s in out] == [None, "HSIL"] and out[1].meta["file_bytes"] == 1348374083


def test_tissuenet_cost_matrix_and_bayes_rule():
    assert np.allclose(TISSUENET_COST, TISSUENET_COST.T) and np.all(np.diag(TISSUENET_COST) == 0)
    y = np.array([0, 1, 2, 3])
    assert cost_score(y, y) == 1.0
    assert cost_score(np.array([3, 3, 3, 3]), y) == pytest.approx(1 - (1.0 + 0.7 + 0.3) / 4)
    # uncertain between normal and cancer: predicting an intermediate grade costs less
    p = np.array([[0.5, 0.0, 0.0, 0.5]])
    assert bayes_decision(p)[0] in (1, 2)


class _Level:
    def __init__(self, w, h, mpp):
        self.width, self.height, self.mpp_x = w, h, mpp


class _FakeISyntax:
    """Two-level stand-in for ``isyntax.ISyntax``: tissue on the left half only."""

    def __init__(self):
        self.img = np.full((2048, 2048, 4), 245, np.uint8)
        self.img[:, :1024, :3] = (180, 90, 160)
        lv = [_Level(2048 >> i, 2048 >> i, 0.25 * 2 ** i) for i in range(4)]

        class W:
            levels = lv
        self.wsi = W()

    def read_region(self, x, y, w, h, level=0):
        f = 2 ** level
        return self.img[y * f:(y + h) * f:f, x * f:(x + w) * f:f]


def test_isyntax_sampler_reads_tissue_at_target_resolution():
    tiles, info = sample_tiles_isyntax(_FakeISyntax(), k=5, seed=0, tile=128)
    assert info["effective_mpp"] == 0.5 and tiles.shape == (5, 128, 128, 3)
    assert tissue_mask(tiles).mean() > 0.9
