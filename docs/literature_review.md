# Literature Synthesis: Cross-Site Calibration and Certification in Computational Pathology (Cervical Primary, Cross-Cancer Extension)

*Week 1 working draft, 5 December 2026 (revised the same day: cervical primary task, cross-cancer extension). Every cited record was verified against Semantic Scholar
(`lit/verified_refs.jsonl`) or, under rate limits, against Crossref, DataCite, Europe PMC or arXiv
(`lit/verified_refs_fallback.jsonl`); keys refer to `docs/references.bib`. The Consensus AI protocol in
`lit/consensus_protocol.md` re-tested each synthesis claim on 12 December 2026: no claim was
contradicted, two were narrowed or quantified, and ten records were added (results log in that file).*

## 1. Scope

The synthesis addresses four questions that together define the SiteCert problem:
(i) how acquisition sites shift histopathology data and model behaviour;
(ii) what is known about AI for cervical biopsy grading across cohorts, and about site effects
that span several cancers;
(iii) which post-hoc tools restore calibration and valid uncertainty under shift, and under what assumptions;
(iv) how many labeled cases a new site must contribute before such guarantees hold.

## 2. Evidence by approach

**Site effects and their measurement.** Deep models trained on TCGA slides can identify the
submitting institution from tissue images, and these site-specific signatures can inflate
accuracy and introduce bias when site correlates with the outcome; site-preserved
cross-validation was proposed as a remedy [howard2021site]. Representation-shift metrics computed
from network activations quantify domain shift in histopathology and track the resulting
performance drop [stacke2021measuring]. Multi-centre challenges make the problem concrete:
CAMELYON17 spans five centres for patient-level nodal staging [bandi2019camelyon17], its WILDS
derivative documents a large in- to out-of-distribution gap across hospitals [koh2021wilds], and
MIDOG isolates scanner-induced shift in mitotic-figure detection [aubreville2023midog]. A causal
taxonomy separates acquisition, prevalence and annotation shift in medical imaging
[castro2020causality]; SiteCert adopts this taxonomy because each mechanism calls for a different
correction. Surveys of domain generalisation in computational pathology catalogue stain
augmentation, normalisation and invariant-feature methods [jahanifar2023dg]. Stain colour
augmentation and normalisation improve cross-centre generalisation [tellez2019quantifying],
building on stain-separation methods [macenko2009; vahadane2016]. Recent analyses show that
pathology foundation models, including widely used general-purpose encoders [chen2024uni], still
encode the medical centre strongly in their embeddings [dejong2025unrobust; komen2024batch].
Features from generic and TCGA-trained CNNs identify the acquisition site among more than 140 TCGA
institutions with 70% and 86% accuracy [dehkharghanian2023biased], and centre information in
foundation-model embeddings propagates to slide-level predictions, with ComBat harmonisation giving
no consistent robustness gain [carretero2026center].
*Where this stops:* these works measure or reduce shift, but none converts a measured shift into
the number of site labels required to restore a calibrated, certified model.

**Cervical biopsy grading.** India has among the highest cervical cancer burdens worldwide (GLOBOCAN
2022 age-standardised incidence 17.71 and mortality 11.15 per 100,000) [india2025femalecancers].
Biopsy histopathology separates normal tissue, LSIL, HSIL and invasive cancer. The two-tier SIL system
improves reproducibility over CIN 1–3, but grading still shows significant inter- and intra-observer
variability [oliveira2023cervical]. Among 19 pathologists, kappa was 0.50 under CIN and 0.59 under SIL
[saglam2017cinsil]; between two experts, multi-tier agreement was kappa 0.56, rising to 0.79 when
diagnoses were dichotomised at HSIL+ [tao2024p16]. The LSIL/HSIL boundary is therefore the main
source of label noise, and this is the annotation-shift mechanism SiteCert must handle.
Computational work is comparatively sparse: an OpenAlex count since 2015 finds 127 deep-learning
histopathology studies for cervical cancer, against 205 for HER2 breast and 467 for colorectal
cancer, with only 4 also addressing calibration or uncertainty (`lit/research_density.json`; a
coarse indicator). Public whole-slide resources are unusually well aligned:
- the TissueNet challenge pooled nearly 5,000 slides from about 20 French pathology centres, and an
  open subset of 1,272 slides spans three scanner vendors and a pathologist-defined error-cost
  matrix [lomenie2022tissuenet];
- a Glasgow cohort releases 2,539 slides from four hospitals with the same four-category scheme
  [mohammadi2025cervical];
- a Portuguese laboratory trained a dysplasia-grading CAD system on 2,000 slides and released its
  600-slide test set [oliveira2023cervical; oliveira2024imp];
- TCGA-CESC adds US multi-site invasive carcinoma [tcga2017cesc].

A conformal-prediction study in cervical atypia evaluates whether prediction sets match expert
judgement, but not their validity across hospitals [hagos2025cervicalcp]. A 2026 benchmark of 18
pathology foundation models for CIN grading (NeurIPS 2026, single dataset of 49 patients) reports
balanced accuracies of 54–57% and does not study site shift or calibration
(https://neurips.cc/virtual/2026/172041). Multi-hospital validation is more mature in cervical
cytology, where whole-slide screening systems were tested on multi-centre sets and across nine
hospitals with sensitivity and specificity as endpoints [cheng2021cervicalwsi; xue2025lbc]. *Where this
stops:* no cervical histology study reports calibration, coverage or labeling budgets across
hospitals, and the cytology studies report discrimination only, although the public data now
permit it.

**Site effects across cancer types.** Site-specific signatures were demonstrated across six TCGA
cancer types [howard2021site], and foundation-model embeddings retain them across organs
[komen2024batch; dejong2025unrobust]. The same health system has released cervical and endometrial
slide sets [mohammadi2025cervical; mohammadi2025endometrial], and TCGA tissue-source sites
contributed several cancers (CESC, UCEC [tcga2013ucec], HNSC [tcga2015hnsc]). Oral cancer offers
India-relevant cohorts for the extension: an Indian two-institution repository [rahman2020oraldb],
the Brazilian NDB-UFES dataset [ribeiro2023ndbufes] and the Chinese Multi-OSCC dataset
[multioscc2025]. Oral epithelial dysplasia grading is notoriously variable [kujan2007oed], and OED
transformation models reach an AUROC of 0.74 externally [shephard2024oed; oedpipeline2025]. The
closest oral uncertainty work applies conformal prediction on a single dataset
[ghosh2026adaconred]. Under-studied cancers can degrade sharply across centres: the OCEAN ovarian
challenge reported top-10 balanced accuracies of 58–66% on a 24-centre test set [asadi2024ocean].
*Where this stops:* site effects are documented per cancer. Nobody has asked whether evidence that
certifies a hospital for one cancer transfers to another.

**Post-hoc calibration.** Modern networks are often overconfident, and temperature scaling is a
strong one-parameter fix in-distribution [guo2017calibration]. ECE originates in Bayesian binning
work [naeini2015ece]; Dirichlet calibration and classwise ECE extend the analysis to multi-class
outputs [kull2019dirichlet]. Binned calibration-error estimates can be biased and need sample-size
care [kumar2019verified]. Under dataset shift, calibration obtained in-domain degrades
[ovadia2019trust]. A study across eight imaging tasks found that models fine-tuned from foundation
models are better calibrated under shift, but that methods improving calibration under shift often
worsen in-distribution calibration [roschewitz2025calibration]. In pathology, uncertainty thresholds set in-domain have been used to flag
low-confidence predictions on external data [dolezal2022uncertainty]. *Where this stops:*
recalibration is fitted on the source or on a convenience sample of the target. No guarantee ties
the target sample size to the residual miscalibration.

**Label-shift estimation.** When only class prevalence changes, Bayes-rule prior correction with
an EM estimate of the target prior is exact in principle [saerens2002adjusting]. Black-box shift
estimation inverts the source confusion matrix [lipton2018bbse], and maximum likelihood with
bias-corrected calibration is a hard-to-beat estimator [alexandari2020mlls]. *Where this stops:*
these estimators assume p(x | y) is invariant. Acquisition shift from stain and scanner differences
violates that assumption, and annotation shift violates it at the label level.

**Shift detection.** Kernel two-sample tests (MMD) [gretton2012mmd] and classifier two-sample
tests [lopezpaz2017c2st] detect distribution change. An empirical study found that black-box
shift detection on model outputs is a strong practical baseline [rabanser2019failing]. Domain-
adaptation theory bounds target error by source error plus a divergence that a domain classifier
can estimate [bendavid2010theory]. *Where this stops:* detection answers whether a site differs,
not how many labels repair the difference.

**Distribution-free uncertainty.** Split conformal prediction gives finite-sample marginal
coverage under exchangeability [angelopoulos2021gentle]. Coverage conditional on the calibration
set follows a Beta law, which yields PAC-style guarantees [vovk2012conditional; park2020pac].
Weighted variants handle covariate shift with known density ratios [tibshirani2019weighted] and
label shift with known class weights [podkopaev2021labelshift]. Non-exchangeable settings incur a
coverage gap bounded by the shift [barber2023beyond]. Conformal risk control and learn-then-test
extend guarantees to monotone losses and multiple risks [angelopoulos2024crc;
angelopoulos2021ltt]. In pathology, conformal prediction has flagged unreliable prostate-biopsy
predictions, including on externally acquired data, where 10–49 external cases sufficed to detect
systematic differences [olsson2022conformal]; detecting a shift is therefore far cheaper than
certifying under it. Coverage conditional on prespecified subgroups can be guaranteed exactly in
finite samples [gibbs2025conditional], which bears on per-site guarantees, and has been applied to
ambiguous oral lesions on a single dataset [ghosh2026adaconred]. *Where this
stops:* the weights that restore validity require assumptions that acquisition shift breaks, and
no work prices, per site, the labeled sample that restores validity.

**Sample size and model updating.** For clinical prediction models, closed-form minimum sample
sizes exist for development [riley2020samplesize] and for external validation, where the precision
of calibration measures is often the binding constraint [riley2021external; riley2024bmj]. Simulation
shows that the rule of thumb of 100 events and 100 non-events gives imprecise calibration estimates,
with one diagnostic model requiring 2,430 participants [snell2021external]. Updating methods,
ranging from recalibration-in-the-large to full revision, improve transported models in new
patients [janssen2008updating]. Learning curves with inverse power-law fits predict the sample
size needed for classifier performance [figueroa2012predicting; hestness2017scaling]. A systematic
review found that most medical-imaging ML studies do not justify their sample size
[balki2019samplesize]. Study-design guidance for cancer diagnostics stresses external validation
[kleppe2021designing]. *Where this stops:* these results address regression models or
discrimination. They do not address post-hoc recalibration of deep classifiers with
distribution-free calibration and coverage certificates under a diagnosed shift type.

## 3. Gap and positioning

The literature supplies three components separately: (a) diagnostics that detect site shift,
(b) corrections that are valid under a specific shift mechanism, and (c) sample-size reasoning for
classical prediction models. No study connects them into a per-site decision for multi-site cervical
pathology, or tests whether such decisions transfer across cancers. Such a decision would use unlabeled data to attribute the shift, choose the correction
the attribution licenses, and state the number of labeled site cases N*(ε, δ) needed to fit and
then certify calibration and coverage. SiteCert targets that connection: first for
cervical biopsy grading across UK, French, Portuguese and US cohorts (MICCAI paper), then across
cancer types at shared hospitals (journal paper).

**Closest work and planned head-to-head comparisons.**

| Closest work | Overlap | Precise difference | Planned comparison |
|---|---|---|---|
| Riley et al. 2021 [riley2021external] | sample size for calibration at external validation | closed-form for regression-model calibration slope/O:E; SiteCert targets post-hoc recalibration of deep classifiers plus distribution-free certificates | apply the Riley calculation to the same targets and compare required n with SiteCert N* |
| Podkopaev & Ramdas 2021 [podkopaev2021labelshift] | label-shift-weighted conformal | assumes invariant p(x \| y); SiteCert diagnoses when that holds and prices the labeled fallback | label-shift weighted vs site-labeled conformal per verdict (implemented) |
| TissueNet challenge [lomenie2022tissuenet] | multi-centre cervical grading with a clinical cost matrix | ranks discrimination under a cost metric; no calibration, coverage or site-level guarantees | SiteCert certificates on the same open data and cost matrix |
| Hagos et al. 2025 [hagos2025cervicalcp] | conformal prediction in cervical atypia | set quality against expert judgement; no cross-hospital validity or sample size | site-labeled vs source-calibrated conformal sets across cervical cohorts |
| Howard et al. 2021 [howard2021site] | site signatures across cancer types | detection and bias of site effects; no transfer of corrections or budgets | cross-cancer N\* and drift transfer over TCGA tissue-source sites (H5) |
| Ghosh et al. 2026 [ghosh2026adaconred] | conformal prediction for oral lesions | single dataset; no shift diagnosis or sample-size guarantee | include in the oral arm of the cross-cancer study |
| Olsson et al. 2022 [olsson2022conformal] | conformal prediction in pathology across labs | flags unreliable cases; does not size the site calibration set | coverage vs labeled site budget curves |
| Kumar et al. 2019 [kumar2019verified] | sample efficiency of calibration error estimation | estimator properties; SiteCert needs a certificate at a target accuracy | compare the SiteCert ECE bound with debiased estimators (Week 12) |

## 4. Implications for design

1. Splits must be patient-level; the oral image datasets carry several images per patient
   (1,224 images from 230 patients; 3,763 patches from 69 patients). The Glasgow cervical cohort
   has one slide per patient.
2. The audit must separate prevalence shift (screening versus referral case mix) from acquisition
   shift (scanner vendor, staining, magnification), because the former admits a label-free fix
   and the latter does not. Annotation shift from LSIL/HSIL or dysplasia grading needs labels to
   detect.
3. Certificates must be finite-sample and assumption-light. Fitting and verification samples
   must be disjoint.
4. Results must be reported with uncertainty (bootstrap or repeated splits, three or more seeds),
   with the strongest simple baselines (temperature scaling, BCTS, prior correction, weighted
   conformal).
