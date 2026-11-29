#!/usr/bin/env bash
# Build the Overleaf zip from manuscript/ and test it from a clean unzip:
# compile in an empty directory and compare page count and text with the official PDF.
set -e
cd "$(dirname "$0")/.."
ZIP=BlockSys2027_injection_overleaf.zip
rm -f "$ZIP"
(cd manuscript && zip -q -X "../$ZIP" main.tex authors.tex sec_*.tex tab_*.tex fig_*.tex numbers.tex refs.bib \
     llncs.cls splncs04.bst aliascnt.sty figures/*.pdf)
T=$(mktemp -d /tmp/claude-0/-workspace-home-zyc-auto/e1d4d1bc-64c5-4d97-8c70-17b39e5daab5/scratchpad/ziptest.XXXX)
unzip -q "$ZIP" -d "$T"
/home/zyc/auto/research/_shared/texbuild.sh "$T" main   # pdflatex -> bibtex -> pdflatex x2 with the shared TinyTeX
echo "zip: $ZIP ($(unzip -l "$ZIP" | tail -1 | awk '{print $2}') files)"
echo "official: $(pdfinfo manuscript/main.pdf | grep Pages)"
echo "clean unzip: $(pdfinfo "$T/main.pdf" | grep Pages)"
pdftotext "$T/main.pdf" "$T/a.txt"; pdftotext manuscript/main.pdf "$T/b.txt"
if cmp -s "$T/a.txt" "$T/b.txt"; then echo "text: identical"; else echo "text: DIFFERENT"; diff "$T/a.txt" "$T/b.txt" | head -20; fi
echo "errors: $(grep -c '^! ' "$T/main.log" || true), undefined: $(grep -c 'undefined' "$T/main.log" || true), overfull: $(grep -c 'Overfull' "$T/main.log" || true)"
grep -c "TBD" "$T/a.txt" | xargs -I{} echo "TBD in PDF text: {}"
rm -rf "$T"
