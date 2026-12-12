# SiteCert: Certifying Site-Level Calibration and Uncertainty for Cross-Hospital Computational Pathology, from Cervical Biopsy Grading to Cross-Cancer Transfer

**Research Problem Statement (Week 1 draft v0.3, prepared 5 December 2026; for review on 12 December 2026)**

Johan S. Varughese, Virtual Research Intern, Department of Bioscience & Engineering, National Institute of Technology Calicut
Advisor: Prof. Rajanikant G. K.

*Scope note. v0.1 targeted HER2 breast cancer and v0.2 targeted oral cancer. v0.3 adopts a two-level scope, chosen after a comparative audit of public data and research density (`lit/research_density.py`):*

- *Primary task (MICCAI paper): cervical biopsy grading (normal / LSIL / HSIL / cancer). Public multi-site whole-slide cohorts from the United Kingdom, France, Portugal and the United States share this label space, span several scanner vendors, and carry well-documented grading variability.*
- *Extension (journal paper): cross-cancer SiteCert. Here the hospital is the unit of certification, and cervical, oral and endometrial cancers are separate tasks. The extension asks whether certification evidence transfers across organs at the same hospital.*

*The statistical framework is unchanged. Advisor confirmation of the revised scope is requested in the Week 1 update.*

---

## Abstract

Deep-learning models for histopathology are developed at one or a few hospitals and deployed at others. Staining, scanners, case mix and grading practice differ between hospitals, and the resulting loss of reliability is most visible in calibration. This project formulates **SiteCert**, a statistical module that, for each prospective deployment site, (i) audits the shift with unlabeled site slides and attributes it to prevalence, acquisition or annotation mechanisms, (ii) selects the post-hoc correction that the attributed mechanism licenses, and (iii) states the number of labeled site cases N\*(ε, δ) required to fit that correction and then certify, with probability at least 1 − δ, calibration error and conformal coverage within tolerance ε. The primary application is cervical biopsy grading. India has among the highest cervical cancer incidence and mortality rates worldwide, and public cohorts from four countries share one grading scheme. The extension tests whether a hospital certified for one cancer requires fewer labels for another (hypothesis H5).

On a semi-synthetic cervical benchmark with six sites:

- Conformal sets calibrated at the source covered only 0.663 of cases at the most strongly shifted site and 0.789 at the site with grading disagreement, against a nominal 0.90. Sets calibrated on site labels covered 0.899 to 0.902.
- Site recalibration with 300 labels reduced ECE from 0.157 to 0.042, and N\*\_fit ranged from 100 to 300 cases.
- A variance-adaptive betting certificate verified calibration at every site (certified ECE bound 0.030–0.075), needing about 787–1,002 verification cases instead of the 2,020 required by the worst-case bound; 110 suffice for coverage.

In a cross-cancer simulation, the ranking of hospitals by drift agreed across cancers (Spearman 0.93) when acquisition effects were hospital-level. Feature harmonisation fitted on a cancer's own unlabeled slides removed most detectable drift but worsened calibration (ECE +0.049). Removing drift without labels is therefore no substitute for certification.

## 1. Background and motivation

India has among the highest cervical cancer burdens worldwide: in GLOBOCAN 2022 estimates, its age-standardised incidence and mortality rates were 17.71 and 11.15 per 100,000 person-years [india2025femalecancers]. Histopathology of cervical biopsies distinguishes normal tissue, low-grade and high-grade squamous intraepithelial lesions (LSIL, HSIL) and invasive cancer, and this distinction decides between surveillance and excisional treatment. The two-tier LSIL/HSIL system improves reproducibility over CIN 1–3, yet grading still shows significant inter- and intra-observer variability [oliveira2023cervical].

AI for cervical histology is less developed than for breast or colorectal cancer. In an OpenAlex count of title and abstract matches since 2015, cervical studies combining deep learning with histopathology numbered 127, against 205 for HER2 breast and 467 for colorectal cancer; only 4 of the cervical studies also address calibration or uncertainty (`lit/research_density.json`). The TissueNet challenge showed that slide-level grading is feasible on multi-centre French data [lomenie2022tissuenet]. A CAD system trained on 2,000 slides from one Portuguese laboratory released a 600-slide test set [oliveira2023cervical; oliveira2024imp]. A recent conformal-prediction study in cervical atypia classification addresses prediction-set quality, not cross-hospital validity [hagos2025cervicalcp].

More broadly, histopathology models carry site-specific signatures across cancer types [howard2021site], pathology foundation models encode the medical centre [dejong2025unrobust; komen2024batch], and calibration obtained in-domain does not survive dataset shift [ovadia2019trust]. A confidently wrong "normal" call on a high-grade lesion is the costliest error in cervical pathology. The reliability of probabilities and uncertainty sets at each deployment site is therefore the property that must be guaranteed.

## 2. Research gap

1. **Shift diagnostics** detect that a site differs [gretton2012mmd; lopezpaz2017c2st; rabanser2019failing] but do not quantify the labels needed to repair the difference.
2. **Shift-specific corrections** are valid only under their own invariance assumptions [saerens2002adjusting; lipton2018bbse; alexandari2020mlls; tibshirani2019weighted; podkopaev2021labelshift]. Stain and scanner differences violate those assumptions.
3. **Sample-size theory** sizes external validation of regression models [riley2020samplesize; riley2021external], not post-hoc recalibration of deep classifiers with distribution-free certificates.
4. **Cross-cancer:** site signatures are documented across cancers [howard2021site], but whether certification evidence for one cancer at a hospital reduces the labeled requirement for another has not been studied.

No study provides a per-site, finite-sample deployment decision for cervical pathology, or for any cancer across hospitals.

## 3. Formal problem

### 3.1 Setting and notation

Let H be a set of hospitals with a designated source h₀, and let C be a set of cancer tasks. Task c at hospital h generates cases (X, Y) ~ P_{h,c}, where X is a slide-level representation from a shared frozen feature extractor and Y ∈ 𝒴_c. The primary task uses 𝒴 = {normal, LSIL, HSIL, cancer} (K = 4, ordinal). A fixed model f_c with logits z_c(x) is trained and calibrated at h₀. Following Castro et al. [castro2020causality], a target hospital t differs from h₀ through

- **prevalence shift**: P_t(y) ≠ P_h₀(y) with P_t(x | y) unchanged, for example a referral colposcopy clinic versus a screening population;
- **acquisition shift**: P_t(x | y) ≠ P_h₀(x | y), from staining, scanner vendor and magnification;
- **annotation shift**: a site-specific channel P_t(ỹ | y), dominated by LSIL/HSIL boundary disagreement.

### 3.2 Calibration and its certified estimate

For fixed confidence bins B₁, …, B_B, ECE_t(g) = Σ_b | E_t[(1{Ŷ = Y} − max_k g_k(X)) · 1{max_k g_k(X) ∈ B_b}] |.

**Proposition 1 (uniform ECE deviation).** For n i.i.d. labeled cases from P_t, with probability at least 1 − δ, | ECE_t^(n)(g) − ECE_t(g) | ≤ r(n) = √( 2 (B ln 2 + ln(1/δ)) / n ). The proof combines Hoeffding's inequality with a union bound over 2ᴮ sign vectors (LaTeX version; `sitecert/certify/bounds.py::ece_radius`).

**Proposition 2 (variance-adaptive ECE certificate).** Because ECE_t(g) = max over s ∈ {−1, 1}ᴮ of s·E[Z], an upper confidence bound on each s·E[Z] at level δ/2ᴮ bounds ECE. With the empirical Bernstein inequality [maurer2009empirical], with probability at least 1 − δ,

ECE_t(g) ≤ max_s [ mean(s·Z) + √(2 V_s L / n) + 14 L / (3(n − 1)) ],  L = B ln 2 + ln(2/δ),

where V_s is the sample variance of s·Z, at most E[(1{Ŷ = Y} − max_k g_k(X))²]. That residual variance is about 0.08–0.15 for a recalibrated classifier, against the worst case of 1 implicit in Proposition 1. A betting confidence bound [waudbysmith2024betting] at the same level is tighter still and is the certificate SiteCert reports (`ece_upper_betting`).

### 3.3 Coverage certificate

Split-conformal coverage with n exchangeable site cases at level α is Beta(k, n + 1 − k) distributed with k = ⌈(n + 1)(1 − α)⌉ [vovk2012conditional]. N_conf(α, ε, δ) is the smallest n with P(coverage ≥ 1 − α − ε) ≥ 1 − δ.

### 3.4 The SiteCert objective

With 𝒜 a recalibration procedure fitted on n labeled site cases (g_n) or on all of them (g_pool), and Δ_t(n) = ECE_t(g_n) − ECE_t(g_pool),

**N\*\_fit,t(ε, δ) = min { n : P[ Δ_t(n) ≤ ε ] ≥ 1 − δ },  N\*\_t = N\*\_fit,t + max{ N_ECE(ε_ECE, δ/2), N_conf(α, ε, δ/2) }.**

Fitting and verification samples are disjoint, and the two certificates share the verification sample at δ/2 each.

### 3.5 Deployment decision

- **READY**: n_t ≥ N\*_t, the certified ECE upper bound meets the clinical tolerance, and coverage meets 1 − α − ε.
- **CONDITIONAL**: the shift is prevalence-explained and not refuted by a labeled consistency test, or n_t ≥ N\*_t / 2.
- **NOT READY**: otherwise.

### 3.6 Cross-cancer transfer (journal extension)

For cancers a ≠ b audited at the same hospitals, transfer holds to the degree that (i) drift statistics and N\*\_fit rank hospitals consistently across cancers, and (ii) a hospital-level correction estimated from cancer a reduces the labeled requirement for cancer b relative to certifying b from scratch.

## 4. Research questions and hypotheses

| | Research question | Hypothesis | Operational test (fixed in advance) |
|---|---|---|---|
| RQ1 | How does cross-site deployment affect calibration relative to discrimination in cervical grading? | **H1**: relative degradation in calibration (ECE, Brier) exceeds that in AUROC across site pairs. | One-sided paired Wilcoxon over site pairs, Holm-corrected. |
| RQ2 | Can unlabeled slides identify which correction suffices? | **H2**: when the audit attributes shift to prevalence, label-free prior correction attains ECE within ε of labeled BCTS; otherwise it does not. | Verdict–oracle agreement, bootstrap 95% CI lower bound > 0.7. |
| RQ3 | Can the labeling budget be predicted before labeling? | **H3**: N\*\_fit increases monotonically with unlabeled drift statistics. | Leave-one-site-out Spearman ρ ≥ 0.6, CI excluding 0. |
| RQ4 | Do stronger representations remove the need for site recalibration? | **H4**: foundation-model features reduce drift and N\*\_fit, but source-calibrated sets still under-cover at shifted sites. | Paired per-site comparisons with bootstrap CIs. |
| RQ5 | Does site certification transfer across cancer types? | **H5**: the institution explains a substantial share of the variance in drift magnitude and N\*\_fit across cancers, and hospital-level evidence from one cancer lowers the labeled requirement for another. | Intraclass correlation of the institution effect across TCGA cancers at the 14 multi-cancer institutions (cluster bootstrap 95% CI excluding 0; pass if ICC ≥ 0.3), plus the Glasgow cervical–endometrial pair; paired comparison of N\* with and without transferred evidence. |

## 5. Evaluation metrics and protocol

- **Discrimination:** macro one-vs-rest AUROC, Macro-F1, accuracy.
- **Calibration:** top-label ECE (15 bins for reporting, 5 fixed bins for certification), classwise ECE, Brier score, NLL.
- **Uncertainty sets:** marginal and worst-class coverage (HSIL is the critical class), set size. Conformal risk control uses costs derived from the pathologist-defined TissueNet error-cost matrix [lomenie2022tissuenet], replacing the current illustrative profile (0.3 / 0.6 / 1.0 / 1.0).
- **Certification:** N\*\_fit with bootstrap intervals, N_ECE, N_conf, certified ECE bound, decision accuracy.
- **Protocol:** patient-level splits, disjoint fitting and verification sets, at least three seeds, bootstrap 95% CIs, Holm correction, script-generated numbers.

## 6. Data

**Primary (cervical):**
- TissueNet open dataset, France: 759 labeled WSIs (1,272 including unlabeled ones) from two main sites with distinct scanner signatures (S01: 243 slides, 40×, 0.226 µm/px; S11: 501 slides, 20×, 0.243 µm/px) plus one 15-slide site; benign / low / high / invasive [lomenie2022tissuenet].
- Glasgow, United Kingdom: 2,540 WSIs (one per patient, 692 GB) from four hospitals, all on one Philips UFS scanner; normal / low-grade / high-grade / malignant [mohammadi2025cervical].
- IMP 2024, Portugal: 600 WSIs; Leica GT450; non-neoplastic / LSIL / HSIL [oliveira2024imp; oliveira2023cervical].
- TCGA-CESC: 279 diagnostic slides from 29 tissue-source sites, dominated by the Medical College of Wisconsin (62) and Barretos Cancer Hospital, Brazil (54); invasive carcinoma only, a label-set shift test [tcga2017cesc].

**Cross-cancer:**
- Glasgow endometrial: 2,909 WSIs from the same health system [mohammadi2025endometrial].
- TCGA institutions contributing several cancers. Tissue-source-site codes are project-specific and are mapped to institutions through the GDC code table. Fourteen institutions contributed at least 40 diagnostic slides to two or more TCGA cancers, including UCEC [tcga2013ucec] and HNSC [tcga2015hnsc].
- Oral cohorts from India, Brazil and China [rahman2020oraldb; ribeiro2023ndbufes; multioscc2025].

The audit is in `docs/datasets.md`.

## 7. Preliminary evidence (semi-synthetic, Week 1)

Generated by `python -m sitecert benchmark` and `python -m sitecert transfer` (tables in `results/benchmark/summary.md`). These numbers come from simulated data and validate the methodology; they are not clinical findings.

1. **Source calibration does not transfer.** Source-calibrated conformal sets covered 0.663 at the severely shifted site, 0.789 at the grading-disagreement site and 0.842 at the pure acquisition-shift site; worst-class coverage fell to 0.601. Site-labeled sets covered 0.899 to 0.902, and conformal risk control held its cost-weighted loss at 0.099 to 0.101 (α = 0.10).
2. **Each correction works only under its own assumption.**
   - Under pure prevalence shift, label-free prior correction lowered ECE from 0.010 to 0.006, and label-shift weighting moved coverage from 0.878 to 0.887.
   - Density-ratio weighting lowered coverage under acquisition shift (0.820 versus 0.842). It only partly recovered coverage at the severe site (0.735 versus 0.663).
3. **Recalibration is label-efficient.** With 300 site labels, ECE fell from 0.157 to 0.042 and the Brier score from 0.479 to 0.295 at the severe site. N\*\_fit(ε = 0.02, δ = 0.1) was 100 to 300 cases.
4. **Variance-adaptive certification cuts the label requirement about fourfold.** In a Monte Carlo study (200 repetitions, true binned ECE 0.051), all certificates covered the true ECE in every repetition. The betting certificate's mean slack at n = 500 (0.079) matched the worst-case certificate's at n = 2,000 (0.082). On the benchmark, certified ECE bounds were 0.030–0.075, and the planning requirement fell from 2,020 to 787–1,002 verification cases per site. Coverage needs 110.
5. **Annotation shift needs labels.** At the grading-disagreement site, the labeled consistency test rejected calibration of the label-free correction (p = 0.003). The site-recalibrated model certifies against the site's own labels and is issued READY with an annotation-shift warning, so the certificate states which label convention it holds for.
6. **Cross-cancer transfer (H5).**
   - With hospital-level acquisition effects, drift ranked hospitals almost identically across cervical, oral and endometrial tasks (Spearman 0.93); with a strong organ-specific component, agreement fell to 0.50.
   - Moment-matching harmonisation fitted on one cancer recovered at most 8% of the drift reduction achieved by fitting on the target cancer. Second moments identify the acquisition map only up to a rotation that depends on each organ's tissue structure. Designing an identifiable transfer mechanism is therefore a research aim of the journal paper.
   - Harmonisation fitted on the target cancer's own unlabeled slides removed most detectable drift (C2ST AUC gain about 0.40) but worsened ECE by 0.049, because it also erased genuine case-mix differences.
   - N\*-rank agreement across five simulated hospitals was unstable (−0.13 to 0.67). Testing H5 requires the larger site sets available in TCGA.

## 8. Scope, assumptions and limitations

- Public, de-identified data only; no clinical deployment claims.
- Acquisition versus mixed shift is not identifiable from unlabeled data once predictions move across class boundaries. The audit commits only to prevalence-explained versus not.
- Proposition 1 is worst-case. Proposition 2 and the betting certificate adapt to the residual variance and are implemented, but their union bound over 2ᴮ sign vectors remains conservative (observed coverage 1.000 in every setting), which leaves room for further tightening (Paper 2).
- **Compute (pre-checked 5 Dec 2026, `docs/week2_precheck.md`):** TCGA slides are read tile by tile over HTTP range requests with no disk use. TissueNet slides sit DEFLATE-compressed inside ZIP archives, and Glasgow slides are iSyntax files; both are processed one slide at a time through a bounded temporary file. Peak disk use is a few GB, and features take under 2 GB. The binding constraint is download volume (about 2.1 TB in total), scheduled as a background job in Weeks 2–4.
- **Site identifiers:** TissueNet encodes the site in the filename prefix, with site and scanner confounded. TCGA codes map to institutions through the GDC table. Glasgow filenames carry no hospital code; if the annotation spreadsheet lacks one, Glasgow is treated as a single-scanner reference centre.
- **Indian component:** no public Indian cervical histology cohort exists. Paper 1 adds a controlled low-resource acquisition stress test (HED stain perturbation within published augmentation ranges [tellez2019quantifying], defocus blur, JPEG recompression and referral-prevalence scenarios), reported as a simulation rather than a characterisation of Indian laboratories. The Indian oral cohort [rahman2020oraldb] anchors Paper 2. A Kerala collaboration would require ethics approval (advisor discussion point).

## 9. Expected contributions

1. A definition and estimator of site sample complexity N\*(ε, δ) with finite-sample calibration and coverage certificates (both papers).
2. An unlabeled drift audit mapped to licensed corrections (both papers).
3. The first multi-country, multi-scanner study of cross-site calibration, coverage and labeling budgets for cervical biopsy grading (MICCAI paper).
4. The first test of whether site certification transfers across cancer types, including the finding that unlabeled harmonisation can remove drift while degrading calibration (journal paper).
5. An open-source, tested Python package and reproducible benchmarks.

## 10. Timeline (26 weeks, 7 December 2026 to 5 June 2027)

| Phase | Weeks | Outcome |
|---|---|---|
| Formulation | 1 | Problem statement, literature synthesis, verified scaffold |
| Cervical data and baselines | 2–5 | Standardised TissueNet / Glasgow / IMP features, calibration baselines, cross-site matrix (H1) |
| Cervical shift, uncertainty and certification | 6–10 | Drift audit (H2), conformal risk control with the TissueNet cost matrix, N\* curves; MICCAI draft |
| MICCAI submission | 10–11 | Paper 1 (deadline to be confirmed) |
| Buffer | 12 | MICCAI contingency, data catch-up, code release v0.1 |
| Cross-cancer extension | 13–18 | Glasgow endometrial, TCGA institutions with per-cancer labeled tasks, oral cohorts; H3, H5; certificate theory (anytime-valid and pooled certificates) |
| Robustness and ablations | 16–18 | Stain interventions, foundation-model features (H4), multi-seed statistics |
| Packaging and journal paper | 19–24 | SiteCert v0.5, results freeze, manuscript and submission (Medical Image Analysis or IEEE TMI) |
| Release and close-out | 25–26 | SiteCert v1.0, JOSS software paper draft, final report, presentation and handover |

## References

All entries in `docs/references.bib` were verified against Semantic Scholar (`lit/verified_refs.jsonl`) or, where the public API was rate-limited, against Crossref, DataCite, Europe PMC or arXiv (`lit/verified_refs_fallback.jsonl`).
