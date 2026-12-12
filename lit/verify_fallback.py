"""Fallback verification via Crossref (DOI registry) and the arXiv API.

Used for candidates that Semantic Scholar has not resolved (rate limits). A record is VERIFIED
only if the registry's title matches the expected title (first 40 alphanumeric characters) or,
for identifier lookups, the identifier resolves. Output: lit/verified_refs_fallback.jsonl.

    python lit/verify_fallback.py
"""
from __future__ import annotations

import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_refs import CANDIDATES, norm  # noqa: E402

OUT = Path(__file__).resolve().parent
UA = {"User-Agent": "SiteCert-literature-verifier/0.1 (academic research; mailto omitted)"}


def crossref(title: str) -> dict | None:
    r = requests.get("https://api.crossref.org/works",
                     params={"query.bibliographic": title, "rows": 3}, headers=UA, timeout=30)
    r.raise_for_status()
    for it in r.json()["message"]["items"]:
        t = (it.get("title") or [""])[0]
        if norm(t)[:40] == norm(title)[:40]:
            year = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
            return {"title": t, "year": year, "venue": (it.get("container-title") or [""])[0],
                    "authors": [f"{a.get('given', '')} {a.get('family', '')}".strip()
                                for a in it.get("author", [])],
                    "doi": it.get("DOI"), "arxiv": None, "url": it.get("URL")}
    return None


def doi_lookup(doi: str) -> dict | None:
    """Crossref first; DataCite for dataset DOIs that Crossref does not register."""
    r = requests.get(f"https://api.crossref.org/works/{doi}", headers=UA, timeout=30)
    if r.status_code == 200:
        it = r.json()["message"]
        return {"title": (it.get("title") or [""])[0],
                "year": (it.get("issued", {}).get("date-parts") or [[None]])[0][0],
                "venue": (it.get("container-title") or [""])[0],
                "authors": [f"{a.get('given', '')} {a.get('family', '')}".strip()
                            for a in it.get("author", [])], "doi": doi, "arxiv": None,
                "url": it.get("URL")}
    r = requests.get(f"https://api.datacite.org/dois/{doi}", timeout=30)
    if r.status_code != 200:
        return europepmc(doi)
    a = r.json()["data"]["attributes"]
    return {"title": a["titles"][0]["title"], "year": a.get("publicationYear"),
            "venue": a.get("publisher", ""), "authors": [c["name"] for c in a.get("creators", [])],
            "doi": doi, "arxiv": None, "url": f"https://doi.org/{doi}", "type": "dataset"}


def europepmc(doi: str) -> dict | None:
    """PubMed Central / Europe PMC record, for articles whose DOI is not yet registered."""
    r = requests.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                     params={"query": f"DOI:{doi}", "format": "json", "resultType": "core"}, timeout=30)
    hits = r.json().get("resultList", {}).get("result", []) if r.status_code == 200 else []
    if not hits:
        return None
    h = hits[0]
    return {"title": h["title"].rstrip("."), "year": int(h["pubYear"]),
            "venue": h.get("journalInfo", {}).get("journal", {}).get("title", ""),
            "authors": [a.get("fullName", "") for a in h.get("authorList", {}).get("author", [])],
            "doi": doi, "arxiv": None, "pmcid": h.get("pmcid"),
            "url": f"https://pmc.ncbi.nlm.nih.gov/articles/{h.get('pmcid')}/",
            "note": "DOI not resolvable at doi.org on 5 Dec 2026; verified via Europe PMC"}


def arxiv(aid: str) -> dict | None:
    r = requests.get("http://export.arxiv.org/api/query", params={"id_list": aid}, timeout=30)
    r.raise_for_status()
    ns = {"a": "http://www.w3.org/2005/Atom"}
    e = ET.fromstring(r.text).find("a:entry", ns)
    if e is None or e.find("a:title", ns) is None:
        return None
    title = re.sub(r"\s+", " ", e.find("a:title", ns).text).strip()
    return {"title": title, "year": int(e.find("a:published", ns).text[:4]), "venue": "arXiv",
            "authors": [a.find("a:name", ns).text for a in e.findall("a:author", ns)],
            "doi": None, "arxiv": aid, "url": f"https://arxiv.org/abs/{aid}"}


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    done = set()
    for f in ("verified_refs.jsonl", "verified_refs_fallback.jsonl"):
        p = OUT / f
        if p.exists():
            done |= {json.loads(l)["key"] for l in p.read_text(encoding="utf-8").splitlines()
                     if l.strip() and json.loads(l)["status"] == "VERIFIED"}
    with open(OUT / "verified_refs_fallback.jsonl", "a", encoding="utf-8") as f:
        for key, q in CANDIDATES:
            if key in done:
                continue
            if q.startswith("arXiv:"):
                rec, src = arxiv(q.split(":", 1)[1]), "arxiv"
            elif q.startswith("DOI:"):
                rec, src = doi_lookup(q.split(":", 1)[1]), "doi-registry"
            else:
                rec, src = crossref(q), "crossref"
            row = {"key": key, "query": q, "status": "VERIFIED" if rec else "NOT_FOUND",
                   "source": src, **(rec or {})}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(row["status"], key, row.get("year"), row.get("venue"), "|", row.get("title"))
            time.sleep(1.5)


if __name__ == "__main__":
    main()
