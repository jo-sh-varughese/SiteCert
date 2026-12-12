import json

import numpy as np

from sitecert.cli import main
from sitecert.data.registry import REGISTRY
from sitecert.data.synthetic import BenchmarkSpec, SiteSpec, default_benchmark, generate_cohort
from sitecert.pipeline import RunConfig, run_benchmark


def test_generator_is_reproducible_and_matches_prevalence():
    a, b = generate_cohort(default_benchmark()), generate_cohort(default_benchmark())
    np.testing.assert_array_equal(a["USA-A"].X, b["USA-A"].X)
    np.testing.assert_allclose(a["GBR-B"].prevalence(4), [0.20, 0.20, 0.40, 0.20], atol=0.03)
    assert a.class_names == ("normal", "LSIL", "HSIL", "cancer")


def test_registry_citations_exist_in_bib():
    from pathlib import Path
    bib = (Path(__file__).resolve().parents[1] / "docs" / "references.bib").read_text("utf-8")
    for d in REGISTRY:
        assert "{" + d.citation + "," in bib, d.citation


def test_run_benchmark_smoke(tmp_path):
    spec = BenchmarkSpec(seed=3, dim=8, sites=[
        SiteSpec("SRC", 1500, (0.4, 0.25, 0.25, 0.1), role="source"),
        SiteSpec("TGT", 1600, (0.2, 0.2, 0.4, 0.2), stain_shift=0.3, scanner_shift=0.5,
                 magnification=20)])
    res = run_benchmark(spec, RunConfig(n_rep=5, n_labeled_fit=100), tmp_path / "r",
                        tmp_path / "f", make_figures=True)
    site = res["sites"][0]
    assert site["certificate"]["status"] in {"READY", "CONDITIONAL", "NOT_READY"}
    assert len(res["figures"]) == 4
    saved = json.loads((tmp_path / "r" / "results.json").read_text())
    assert saved["sites"][0]["site"] == "TGT"


def test_cli_nstar(capsys):
    main(["nstar", "--alpha", "0.1", "--eps", "0.05", "--delta", "0.1"])
    out = json.loads(capsys.readouterr().out)
    assert out["conformal_pac_exact_beta"] < out["conformal_pac_dkw"]
