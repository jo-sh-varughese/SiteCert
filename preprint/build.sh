#!/usr/bin/env bash
# Regenerate, compile and package the preprint.
#   bash preprint/build.sh   ->  preprint/main.pdf, preprint/sitecert_preprint_arxiv.zip
# The zip holds the flat LaTeX source with the .bbl (arXiv does not run bibtex) and is
# test-compiled in an empty folder before the script reports success.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
export PYTHONPATH="$root"

python "$here/verify_identities.py" >/dev/null
python "$here/make_preprint_assets.py"

cd "$here"
pdflatex -interaction=nonstopmode main.tex >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
grep -q "^!" main.log && { echo "FAILED compile (see main.log)"; exit 1; }

zip=sitecert_preprint_arxiv.zip
rm -f "$zip"
python - "$zip" <<'PY'
import sys, zipfile
files = ["main.tex", "main.bbl", "references.bib", "generated/numbers.tex",
         "generated/tab_benchmark.tex", "generated/tab_certificates.tex",
         "generated/tab_transfer.tex", "figures/conformal_coverage.png",
         "figures/sample_complexity.png"]
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f)
PY

test_dir="$root/.cache/preprint_ziptest"
rm -rf "$test_dir" && mkdir -p "$test_dir"
python -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$zip" "$test_dir"
(cd "$test_dir" && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null)
grep -q "^!" "$test_dir/main.log" && { echo "FAILED zip test-compile"; exit 1; }
pages=$(pdfinfo "$test_dir/main.pdf" | awk '/^Pages/ {print $2}')
echo "OK main.pdf and $zip (zip test-compiled: $pages pages)"
