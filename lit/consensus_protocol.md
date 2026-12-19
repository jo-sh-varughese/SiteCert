# Consensus AI evidence protocol (Week 1)

**Status (5 Dec 2026, superseded by the 12 Dec run below):** the Consensus MCP server (`https://mcp.consensus.app/mcp`) is registered
but was not yet authenticated in the drafting session (HTTP 401 until the OAuth
sign-in via `/mcp` completes). The Week 1 synthesis was therefore grounded in 73 records verified
one by one against Semantic Scholar (`lit/verified_refs.jsonl`), with Crossref, DataCite, Europe PMC
and arXiv as fallback registries under rate limits (`lit/verified_refs_fallback.jsonl`), plus targeted web verification of
dataset facts. The queries below are to be executed through Consensus on **Mon 7 Dec 2026** (Week 1
Day 1). Each finding is recorded in the table with the Consensus result link and then
cross-checked against `docs/references.bib`. Any claim in `docs/literature_review.md` that
Consensus contradicts is revised and logged in the diary.

## Query clusters

| # | Cluster | Consensus queries (verbatim) | Claims they test |
|---|---|---|---|
| C1 | Cross-site shift in computational pathology | "Does deep learning performance in histopathology degrade on slides from external hospitals?"; "Do pathology foundation model embeddings encode the medical centre of origin?" | Site signatures exist and degrade external performance (Howard 2021; Stacke 2020; de Jong 2025; Kömen 2024) |
| C2 | Cervical grading AI and cross-cancer site effects | "How reproducible is LSIL/HSIL grading of cervical biopsies between pathologists?"; "Does deep learning for cervical histopathology generalise across hospitals and scanners?"; "Are site-specific batch effects in histopathology shared across cancer types?" | Grading variability (Oliveira 2023); sparse cross-site cervical evidence (TissueNet 2022); site signatures across cancers (Howard 2021) |
| C3 | Calibration under shift | "Does post-hoc temperature scaling remain calibrated under dataset shift?"; "Are deep learning models in medical imaging calibrated on external data?" | Calibration degrades under shift even after in-domain recalibration (Ovadia 2019; Guo 2017) |
| C4 | Distribution-free uncertainty under shift | "Does conformal prediction maintain coverage under distribution shift in medical imaging?"; "Conformal prediction for pathology diagnosis uncertainty" | Coverage requires exchangeability or correct weights (Tibshirani 2019; Podkopaev 2021; Barber 2023; Olsson 2022) |
| C5 | Sample size for validation / recalibration | "What sample size is required for external validation of a clinical prediction model's calibration?"; "How many samples are needed to recalibrate a prediction model at a new hospital?" | Calibration precision drives validation sample size (Riley 2021; Snell-type simulation; Janssen 2008) |

## Inclusion and exclusion criteria (documented 12 December 2026)

These are the criteria applied by the verification pipeline (`lit/verify_refs.py`, `lit/make_bib.py`)
and in the results log below, written down here so that later additions follow the same rules.

**Inclusion.** A record is cited only if it
1. addresses one of the synthesis questions (site shift; cervical grading and cross-cancer site
   effects; calibration under shift; distribution-free uncertainty under shift; sample size for
   validation or recalibration), or supplies a dataset or burden statistic used in the project;
2. resolves in Semantic Scholar, or in Crossref, DataCite, Europe PMC or arXiv under rate limits,
   with matching title, year and first author; and
3. is peer-reviewed, or is a preprint that is cited as such (`@misc`) because no peer-reviewed
   version exists.

**Exclusion.** A record is not cited if it
1. cannot be resolved in any registry, or resolves only to a mismatched record;
2. reports a task-specific model without evidence on site shift, calibration, uncertainty or
   sample size (for example, foundation-model or recurrence-score papers returned under C1); or
3. comes from a different modality and would be used as histology evidence. Cervical cytology and
   colposcopy studies are cited as context only.

## Results log (executed 12 December 2026)

All ten queries were run verbatim through the Consensus MCP search tool without filters. The tool
was used without a signed-in account, which limits each query to the top 3 papers and gives no
Consensus Meter, so the log records the papers returned rather than a meter verdict. New papers were
verified with `lit/verify_refs.py` (all 10 VERIFIED) and added to `docs/references.bib` (75 to 85
entries).

| Cluster | Query | Key papers returned | New in bib | Agreement with current synthesis |
|---|---|---|---|---|
| C1 | External-hospital degradation | CHIEF foundation model, 24 hospitals (Wang 2024); Oncotype-DX from H&E, six external cohorts (Shamai 2026); V7-DiVA colorectal MIL (Sun 2026) | none (task-specific model papers, not shift evidence) | Agrees. All three report external validation as necessary; V7-DiVA states that independent calibration is still required before clinical use. |
| C1 | Centre encoded in FM embeddings | de Jong 2025; Kömen 2024; Carretero 2026 | `carretero2026center` | Agrees and extends: centre information propagates to WSI-level predictions; ComBat gives no consistent gain, matching the SiteCert harmonisation result (ECE +0.049). |
| C2 | LSIL/HSIL reproducibility | Tao 2024 (kappa 0.56 multi-tier, 0.79 at HSIL+); Albayrak 2021; Sağlam 2017 (19 pathologists, kappa 0.50 CIN vs 0.59 SIL) | `tao2024p16`, `saglam2017cinsil` | Agrees; now quantified in the review. The LSIL/HSIL boundary carries most disagreement. |
| C2 | Cervical DL across hospitals and scanners | Cheng 2021 (cytology WSI, multi-centre); Xue 2025 (cytology, nine hospitals); Ahmed 2023 (cervicography, multi-device) | `cheng2021cervicalwsi`, `xue2025lbc` | **Qualified.** Multi-hospital validation exists in cytology and colposcopy, not histology, and reports discrimination only. The gap claim was narrowed to cervical histology. |
| C2 | Site effects shared across cancers | Howard 2021; Howard 2020 preprint; Dehkharghanian 2023 (site predicted with 70–86% accuracy, >140 TCGA institutions) | `dehkharghanian2023biased` | Agrees; supports the H5 institution-effect design. |
| C3 | Temperature scaling under shift | Ovadia 2019; Roschewitz 2025 (TMLR, eight tasks); Balanya 2024 | `roschewitz2025calibration` | Agrees and extends: FM-fine-tuned models are better calibrated under shift, but not shift-proof; supports H4. |
| C3 | Medical imaging calibration on external data | Ong Ly 2024 (shortcut learning); Yu 2022 (81% of 86 radiology algorithms dropped externally); Zech 2018 | none (discrimination, not calibration) | Agrees on external degradation. None of the three reports calibration, which supports the calibration gap. |
| C4 | Conformal coverage under shift | Barber 2023; Gibbs 2025 (conditional guarantees); Kwon 2026 (weighted conformal most robust under temporal shift, sepsis) | `gibbs2025conditional` | Agrees; Gibbs 2025 is relevant to per-site (group-conditional) coverage. |
| C4 | Conformal prediction in pathology | Olsson 2022; Angelopoulos 2023; Cortes-Gomez 2025 | none (already cited or off-task) | Agrees. Olsson: 10–49 external cases sufficed to detect systematic differences, so detection is far cheaper than certification. |
| C5 | Sample size for external calibration validation | Riley 2024 (BMJ part 3); Snell 2021 (100-event rule imprecise; 2,430 participants in one example); Riley 2021 (9,835 participants, driven by calibration slope) | `riley2024bmj`, `snell2021external` | Agrees: calibration is the binding constraint, consistent with SiteCert's 2,020 (ECE) versus 110 (coverage) verification sizes. |
| C5 | Samples to recalibrate at a new hospital | Riley 2024; Riley 2021; Snell 2021 | (as above) | No direct evidence on recalibration sample size for deep classifiers was returned, which supports the stated gap. |

**Outcome.** No synthesis claim was contradicted. One claim was narrowed (the cervical gap now refers
to histology, with cytology work acknowledged), one was quantified (grading reproducibility), and
five were strengthened with new evidence. Changes were made in `docs/literature_review.md`.
