# SiteCert

**Statistical site-calibration, domain-drift auditing and sample-complexity certification for cross-hospital computational pathology.**

**Preprint:** J. S. Varughese, *SiteCert: Finite-Sample Label-Budget Certificates for Site-Level Calibration and Coverage in Cross-Hospital Computational Pathology*, Zenodo, 2026. [doi:10.5281/zenodo.25134588](https://doi.org/10.5281/zenodo.25134588). Source and build script: [`preprint/`](preprint/).

- **Paper 1 (MICCAI):** cervical biopsy grading (normal / LSIL / HSIL / cancer) across UK, French, Portuguese and US whole-slide cohorts.
- **Paper 2 (journal):** cross-cancer SiteCert (cervical, endometrial, oral) at shared hospitals, testing whether site certification transfers across cancer types (H5).

*Scope history (5 Dec 2026): HER2 breast (v0.1), then oral cancer (v0.2), then cervical primary with a cross-cancer extension (v0.3), chosen on data alignment and an OpenAlex research-density audit (`lit/research_density.py`). Advisor confirmation is pending.*

Johan S. Varughese, Virtual Research Intern, Department of Bioscience & Engineering, NIT Calicut. Advisor: Prof. Rajanikant G. K.
Internship term: 7 December 2026 to 5 June 2027 (26 weeks).

For each prospective deployment site, SiteCert:

1. **audits** the site shift with unlabeled data (C2ST, MMD, BBSD, plus a prior-reweighted residual test) and attributes it to prevalence versus other mechanisms;
2. **corrects** with the method that the attribution licenses (label-free prior correction, temperature scaling or BCTS; label-shift- or covariate-shift-weighted conformal prediction; conformal risk control with clinical costs);
3. **certifies** by stating the labeled site sample N\*(ε, δ) required to fit the correction and then verify calibration (finite-sample ECE bound) and coverage (exact Beta law). The result is a READY / CONDITIONAL / NOT READY certificate.

The formal problem is in [`docs/problem_statement.md`](docs/problem_statement.md) (PDF: `docs/problem_statement.pdf`).
## Quickstart (CPU only, no paid services)

```bash
pip install -e .[dev]            # numpy, scipy, scikit-learn, matplotlib, pytest
python -m pytest                 # 52 tests: statistical guarantees are checked numerically
python -m sitecert benchmark     # semi-synthetic 6-site cervical benchmark (normal/LSIL/HSIL/cancer) -> results/, figures/ (~40 s)
python -m sitecert transfer      # cross-cancer transfer study (H5) -> results/transfer/
python -m sitecert nstar --alpha 0.1 --eps 0.05 --delta 0.1   # closed-form verification sizes
python -m sitecert datasets      # public cohort registry (cervical primary, cross-cancer)
python -m sitecert manifest --budget-gb 650   # download list under a hard cap (260 / 430 / 650 GB tiers)
python -m sitecert cohorts      # harmonised cervical slide table + patient-level splits -> data/meta/cervical_slides.csv
python scripts/fetch_pilot.py --cohort imp --n 30   # resumable tile fetch into data/tiles/ (K = 64, 112 um patches)
python scripts/encode_tiles.py --encoder lunit_bt_rn50   # tile cache -> slide features
python reports/real_drift_audit.py --features data/features/week2_lunit_bt_rn50 --stress-site PRT
python reports/benchmark_summary.py   # Markdown + LaTeX tables generated from results.json
```

## Storage (small laptop disks)

Slides are never stored. TCGA slides are read tile by tile over HTTP range requests (about 7 MB
per slide instead of 0.5–2 GB). TissueNet and Glasgow slides pass through one temporary file
that is deleted after feature extraction. Every SiteCert process calls
`sitecert.workspace.activate()`, which keeps temp files and model caches on the project drive,
and `disk_guard()` stops downloads that would leave under 20 GB free. Features for the whole
project take under 2 GB.

## Repository map

| Path | Contents |
|---|---|
| `sitecert/data` | cohort schema, public-dataset registry, seeded semi-synthetic cervical benchmark and cross-cancer generator with hospital-shared acquisition maps |
| `sitecert/drift` | MMD and classifier two-sample tests, density ratios, BBSE / MLLS, BBSD, drift audit, labeled calibration consistency test |
| `sitecert/calibration` | ECE, classwise ECE, Brier, NLL, AUROC, Macro-F1, bootstrap CIs; temperature scaling, BCTS, prior correction |
| `sitecert/conformal` | split (LAC / APS), label-shift-weighted and covariate-shift-weighted conformal; conformal risk control with per-label-space clinical costs |
| `sitecert/certify` | Hoeffding, Clopper–Pearson, worst-case and variance-adaptive (empirical Bernstein, betting) ECE certificates, conformal PAC sizes, learning-curve N\* estimation, deployment certificate |
| `sitecert/viz` | reliability diagrams, sample-complexity curves, drift heatmap, coverage bars |
| `sitecert/pipeline.py` | end-to-end run with disjoint fitting and verification samples |
| `sitecert/transfer.py` | cross-cancer transfer study: drift/N\* rank agreement and harmonisation transfer (H5) |
| `docs/` | problem statement (MD + LaTeX + PDF), literature synthesis, dataset audit, `roadmap.json`, verified `references.bib` |
| `lit/` | Semantic Scholar verification (`verify_refs.py`, `verified_refs.jsonl`), bib builder, Consensus AI protocol |

## Evidence standards

- Every citation in `docs/references.bib` is generated from a verified registry record: Semantic Scholar (`lit/verified_refs.jsonl`), or Crossref, DataCite, Europe PMC or arXiv as fallbacks under rate limits (`lit/verified_refs_fallback.jsonl`). Years are corrected to the published venue where the record holds a preprint year, and each override states its basis in `lit/make_bib.py`.
- Every reported number is generated from `results/*.json` by a script.
- Semi-synthetic results validate methodology only. Real-cohort results begin in Week 2.

## Citation

```bibtex
@misc{varughese2026sitecert,
  author    = {Varughese, Johan S.},
  title     = {{SiteCert}: Finite-Sample Label-Budget Certificates for Site-Level Calibration
               and Coverage in Cross-Hospital Computational Pathology},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25134588},
  url       = {https://doi.org/10.5281/zenodo.25134588},
  note      = {Preprint, version 1}
}
```
