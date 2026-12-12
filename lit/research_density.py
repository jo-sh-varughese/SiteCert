"""Research-density comparison of candidate cancers via the OpenAlex works API (free, no key).

Counts works whose title/abstract match each query, 2015 onwards, so the comparison is
reproducible. Counts are a coarse proxy for how crowded a topic is, not a quality measure.

    python lit/research_density.py   ->  lit/research_density.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

CANCERS = {
    "breast (HER2 reference)": '(breast) AND (HER2)',
    "oral (OSCC / dysplasia)": '("oral squamous cell carcinoma" OR "oral epithelial dysplasia" OR "oral cancer")',
    "cervical (histology / CIN)": '("cervical intraepithelial neoplasia" OR "cervical cancer" OR "cervical biopsy")',
    "ovarian (histotype)": '("ovarian cancer" OR "ovarian carcinoma")',
    "endometrial": '("endometrial cancer" OR "endometrial carcinoma")',
    "colorectal (reference, crowded)": '("colorectal cancer")',
}
FACETS = {
    "dl_histopathology": '("deep learning") AND (histopathology OR "whole slide")',
    "plus_shift": '("deep learning") AND (histopathology OR "whole slide") AND ("domain shift" OR "multi-centre" OR "multicenter" OR "external validation")',
    "plus_uncertainty": '("deep learning") AND (histopathology OR "whole slide") AND (calibration OR "conformal prediction" OR "uncertainty quantification")',
}


def count(query: str) -> int | None:
    for attempt in range(5):
        r = requests.get("https://api.openalex.org/works",
                         params={"filter": "from_publication_date:2015-01-01,title_and_abstract.search:" + query,
                                 "per-page": 1}, timeout=30)
        if r.status_code == 429:
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code != 200:
            return None
        return r.json()["meta"]["count"]
    return None


def main() -> None:
    out = {}
    for name, cq in CANCERS.items():
        out[name] = {f: count(f"{cq} AND {fq}") for f, fq in FACETS.items()}
        print(name, out[name], flush=True)
        time.sleep(0.5)
    Path(__file__).with_name("research_density.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
