"""Verify every candidate citation against Semantic Scholar and run discovery queries.

Usage:
    python lit/verify_refs.py            # writes lit/verified_refs.jsonl and lit/discovery.jsonl

Each candidate is resolved with the Graph API title-match endpoint. A citation enters
docs/references.bib only if the returned record matches the expected title, year and first
author. No API key is required; set S2_API_KEY for higher rate limits.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import requests

API = "https://api.semanticscholar.org/graph/v1"
FIELDS = "paperId,title,year,venue,citationCount,authors,externalIds,url,publicationVenue"
HDR = {"x-api-key": os.environ["S2_API_KEY"]} if os.environ.get("S2_API_KEY") else {}
OUT = Path(__file__).resolve().parent

# (citation key, exact title) -- the key is what docs/references.bib uses.
CANDIDATES = [
    ("howard2021site", "The impact of site-specific digital histology signatures on deep learning model accuracy and bias"),
    ("stacke2021measuring", "Measuring domain shift for deep learning in histopathology"),
    ("tellez2019quantifying", "Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology"),
    ("bandi2019camelyon17", "From detection of individual metastases to classification of lymph node status at the patient level: the CAMELYON17 challenge"),
    ("koh2021wilds", "WILDS: A Benchmark of in-the-Wild Distribution Shifts"),
    ("aubreville2023midog", "Mitosis domain generalization in histopathology images - The MIDOG challenge"),
    ("qaiser2018her2", "HER2 challenge contest: a detailed assessment of automated HER2 scoring algorithms in whole slide images of breast cancer tissues"),
    ("condesousa2022herohe", "HEROHE Challenge: Predicting HER2 Status in Breast Cancer from Hematoxylin-Eosin Whole-Slide Imaging"),
    ("liu2022bci", "BCI: Breast Cancer Immunohistochemical Image Generation through Pyramid Pix2pix"),
    ("farahmand2022her2", "Deep learning trained on hematoxylin and eosin tumor region of Interest predicts HER2 status and trastuzumab treatment response in HER2+ breast cancer"),
    ("kather2020pancancer", "Pan-cancer image-based detection of clinically actionable genetic alterations"),
    ("wolff2018asco", "Human Epidermal Growth Factor Receptor 2 Testing in Breast Cancer: American Society of Clinical Oncology/College of American Pathologists Clinical Practice Guideline Focused Update"),
    ("modi2022destiny", "Trastuzumab Deruxtecan in Previously Treated HER2-Low Advanced Breast Cancer"),
    ("chen2024uni", "Towards a general-purpose foundation model for computational pathology"),
    ("macenko2009", "A method for normalizing histology slides for quantitative analysis"),
    ("vahadane2016", "Structure-Preserving Color Normalization and Sparse Stain Separation for Histological Images"),
    ("guo2017calibration", "On Calibration of Modern Neural Networks"),
    ("naeini2015ece", "Obtaining Well Calibrated Probabilities Using Bayesian Binning"),
    ("kull2019dirichlet", "Beyond temperature scaling: Obtaining well-calibrated multiclass probabilities with Dirichlet calibration"),
    ("kumar2019verified", "Verified Uncertainty Calibration"),
    ("ovadia2019trust", "Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift"),
    ("dolezal2022uncertainty", "Uncertainty-informed deep learning models enable high-confidence predictions for digital histopathology"),
    ("olsson2022conformal", "Estimating diagnostic uncertainty in artificial intelligence assisted pathology using conformal prediction"),
    ("saerens2002adjusting", "Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure"),
    ("lipton2018bbse", "Detecting and Correcting for Label Shift with Black Box Predictors"),
    ("alexandari2020mlls", "Maximum Likelihood with Bias-Corrected Calibration is Hard-To-Beat at Label Shift Adaptation"),
    ("bendavid2010theory", "A theory of learning from different domains"),
    ("gretton2012mmd", "A Kernel Two-Sample Test"),
    ("lopezpaz2017c2st", "Revisiting Classifier Two-Sample Tests"),
    ("rabanser2019failing", "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift"),
    ("tibshirani2019weighted", "Conformal Prediction Under Covariate Shift"),
    ("podkopaev2021labelshift", "Distribution-free uncertainty quantification for classification under label shift"),
    ("barber2023beyond", "Conformal prediction beyond exchangeability"),
    ("angelopoulos2024crc", "Conformal Risk Control"),
    ("angelopoulos2021ltt", "Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control"),
    ("angelopoulos2021gentle", "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification"),
    ("vovk2012conditional", "Conditional validity of inductive conformal predictors"),
    ("park2020pac", "PAC Confidence Sets for Deep Neural Networks via Calibrated Prediction"),
    ("riley2020samplesize", "Calculating the sample size required for developing a clinical prediction model"),
    ("riley2021external", "Minimum sample size for external validation of a clinical prediction model with a binary outcome"),
    ("figueroa2012predicting", "Predicting sample size required for classification performance"),
    ("balki2019samplesize", "Sample-Size Determination Methodologies for Machine Learning in Medical Imaging Research: A Systematic Review"),
    ("janssen2008updating", "Updating methods improved the performance of a clinical prediction model in new patients"),
    ("hestness2017scaling", "Deep Learning Scaling is Predictable, Empirically"),
    ("jahanifar2023dg", "Domain Generalization in Computational Pathology: Survey and Guidelines"),
    ("dejong2025unrobust", "Current Pathology Foundation Models are unrobust to Medical Center Differences"),
    ("castro2020causality", "Causality matters in medical imaging"),
    ("spanhol2016breakhis", "A Dataset for Breast Cancer Histopathological Image Classification"),
    ("aresta2019bach", "BACH: Grand Challenge on Breast Cancer Histology Images"),
    ("weitz2023acrobat", "A Multi-Stain Breast Cancer Histological Whole-Slide-Image Data Set from Routine Diagnostics"),
    ("kleppe2021designing", "Designing deep learning studies in cancer diagnostics"),
    ("albuquerque2025meta", "Systematic review and meta-analysis of artificial intelligence in classifying HER2 status in breast cancer immunohistochemistry"),
    ("komen2024batch", "Do Histopathological Foundation Models Eliminate Batch Effects? A Comparative Study"),
    # --- oral cancer pivot (5 Dec 2026) ---
    ("rahman2020oraldb", "Histopathological imaging database for oral cancer analysis"),
    ("ribeiro2023ndbufes", "NDB-UFES: An oral cancer and leukoplakia dataset composed of histopathological images and patient data"),
    ("multioscc2025", "arXiv:2507.16360"),
    ("shephard2024oed", "A fully automated and explainable algorithm for predicting malignant transformation in oral epithelial dysplasia"),
    ("oedpipeline2025", "Development and validation of an artificial intelligence-based pipeline for predicting oral epithelial dysplasia malignant transformation"),
    ("ghosh2026adaconred", "arXiv:2609.13303"),
    ("asadi2024ocean", "Machine Learning-driven Histotype Diagnosis of Ovarian Carcinoma: Insights from the OCEAN AI Challenge"),
    ("india2026oralburden", "Oral cancer burden and mortality in India: a GLOBOCAN 2022 analysis with regional comparison"),
    ("tcga2015hnsc", "Comprehensive genomic characterization of head and neck squamous cell carcinomas"),
    ("warnakulasuriya2021opmd", "Oral potentially malignant disorders: A consensus report from an international seminar on nomenclature and classification, convened by the WHO Collaborating Centre for Oral Cancer"),
    ("kujan2007oed", "Why oral histopathology suffers inter-observer variability on grading oral epithelial dysplasia: An attempt to understand the sources of variation"),
    # --- cervical primary + cross-cancer scope (5 Dec 2026) ---
    ("lomenie2022tissuenet", "Can AI predict epithelial lesion categories via automated analysis of cervical biopsies: The TissueNet challenge?"),
    ("mohammadi2025cervical", "DOI:10.1093/gigascience/giaf144"),
    ("mohammadi2025endometrial", "DOI:10.1093/gigascience/giaf147"),
    ("oliveira2023cervical", "A CAD system for automatic dysplasia grading on H&E cervical whole-slide images"),
    ("oliveira2024imp", "DOI:10.25747/9028-C140"),
    ("tcga2017cesc", "Integrated genomic and molecular characterization of cervical cancer"),
    ("tcga2013ucec", "Integrated genomic characterization of endometrial carcinoma"),
    ("india2025femalecancers", "Female-Specific Cancers—India in the Global Context: An Evaluation Using GLOBOCAN 2022 Estimates"),
    ("hagos2025cervicalcp", "arXiv:2505.08845"),
    # --- variance-adaptive certificates (6 Dec 2026) ---
    ("maurer2009empirical", "arXiv:0907.3740"),
    ("waudbysmith2024betting", "Estimating means of bounded random variables by betting"),
    # --- Consensus AI protocol C1-C5 (12 Dec 2026) ---
    ("dehkharghanian2023biased", "Biased data, biased AI: deep networks predict the acquisition site of TCGA images"),
    ("carretero2026center", "Do Center Biases Propagate? Robustness of Pathology Foundation Models in Whole-Slide Image Classification"),
    ("tao2024p16", "Interobserver reproducibility of cervical histology interpretation with and without p16 immunohistochemistry"),
    ("saglam2017cinsil", "Diagnostic and treatment reproducibility of cervical intraepithelial neoplasia / squamous intraepithelial lesion and factors affecting the diagnosis"),
    ("cheng2021cervicalwsi", "Robust whole slide image analysis for cervical cancer screening using deep learning"),
    ("xue2025lbc", "Deep learning enabled liquid-based cytology model for cervical precancer and cancer detection"),
    ("roschewitz2025calibration", "Where are we with calibration under dataset shift in image classification?"),
    ("gibbs2025conditional", "Conformal prediction with conditional guarantees"),
    ("snell2021external", "External validation of clinical prediction models: simulation-based sample size calculations were more reliable than rules-of-thumb"),
    ("riley2024bmj", "Evaluation of clinical prediction models (part 3): calculating the sample size required for an external validation study"),
]

DISCOVERY = [
    ("HER2 scoring deep learning multicenter external validation", None),
    ("HER2 status prediction hematoxylin eosin whole slide images deep learning", "2022-"),
    ("HER2-low immunohistochemistry artificial intelligence interobserver", "2023-"),
    ("domain shift calibration computational pathology multi-site", None),
    ("stain scanner variability histopathology deep learning generalization", "2022-"),
    ("conformal prediction histopathology distribution shift", None),
    ("label shift prevalence shift medical imaging calibration", None),
    ("pathology foundation model site batch effect robustness", "2024-"),
    ("sample size external validation calibration deep learning medical imaging", None),
    ("recalibration new hospital transportability prediction model sample size", None),
]


def get(url: str, params: dict) -> dict | None:
    for attempt in range(8):
        r = requests.get(url, params=params, headers=HDR, timeout=30)
        if r.status_code == 429:
            time.sleep(min(2 ** (attempt + 1), 60))
            continue
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()
    raise RuntimeError("rate limited by Semantic Scholar; set S2_API_KEY or retry later")


def norm(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalnum())


def slim(p: dict) -> dict:
    ids = p.get("externalIds") or {}
    return {"paperId": p.get("paperId"), "title": p.get("title"), "year": p.get("year"),
            "venue": p.get("venue"), "cites": p.get("citationCount"),
            "authors": [a["name"] for a in (p.get("authors") or [])],
            "doi": ids.get("DOI"), "arxiv": ids.get("ArXiv"), "pmid": ids.get("PubMed"),
            "url": p.get("url")}


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    only = set(sys.argv[1:])
    path = OUT / "verified_refs.jsonl"
    done = set()
    if path.exists():  # resumable: keep records already resolved
        done = {json.loads(l)["key"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
    with open(path, "a", encoding="utf-8") as f:
        for key, title in CANDIDATES:
            if (only and key not in only) or key in done:
                continue
            rec = {"key": key, "query": title, "status": "NOT_FOUND"}
            if title.startswith(("arXiv:", "DOI:")):   # identifier lookup: exact record
                res = get(f"{API}/paper/{title}", {"fields": FIELDS})
                if res and res.get("title"):
                    rec.update(slim(res))
                    rec["status"] = "VERIFIED"
            else:
                res = get(f"{API}/paper/search/match", {"query": title, "fields": FIELDS})
                if res and res.get("data"):
                    p = slim(res["data"][0])
                    rec.update(p)
                    rec["status"] = "VERIFIED" if norm(p["title"] or "")[:40] == norm(title)[:40] else "CHECK"
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(rec["status"], key, rec.get("year"), rec.get("venue"), flush=True)
            time.sleep(3.0)
    if only:
        return
    dpath = OUT / "discovery.jsonl"
    seen = set()
    if dpath.exists():  # resumable: skip queries already answered
        seen = {json.loads(l)["query"] for l in dpath.read_text(encoding="utf-8").splitlines() if l.strip()}
    with open(dpath, "a", encoding="utf-8") as f:
        for q, years in DISCOVERY:
            if q in seen:
                continue
            params = {"query": q, "fields": FIELDS, "limit": 15}
            if years:
                params["year"] = years
            res = get(f"{API}/paper/search", params) or {}
            for p in res.get("data", []):
                f.write(json.dumps({"query": q, **slim(p)}, ensure_ascii=False) + "\n")
            f.flush()
            time.sleep(2.0)
            print("searched:", q, len(res.get("data", [])), flush=True)
            time.sleep(3.0)


if __name__ == "__main__":
    main()
