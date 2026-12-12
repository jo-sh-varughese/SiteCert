# Consensus AI evidence protocol (Week 1)

**Status (5 Dec 2026):** the Consensus MCP server (`https://mcp.consensus.app/mcp`) is registered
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

## Results log (to be filled from Consensus)

| Cluster | Query | Consensus meter / summary | Key papers returned | New papers not in bib | Agreement with current synthesis |
|---|---|---|---|---|---|
| C1 | | | | | |
| C2 | | | | | |
| C3 | | | | | |
| C4 | | | | | |
| C5 | | | | | |
