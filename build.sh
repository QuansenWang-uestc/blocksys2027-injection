#!/usr/bin/env bash
# Rebuild numbers, tables, figures and the PDFs from the stored result files (no GPU needed).
set -e
cd "$(dirname "$0")"
PY=$LOCAL_PATH
PLOT=$LOCAL_PATH
$PY code/r3/make_table_templates.py
[ -f results/r3/strata_confirm4.json ] && $PY code/r3/make_strata_table.py
$PY code/r3/write_numbers_r3.py
$PLOT figures_src/make_figures_r3.py
bash $LOCAL_PATH figures_src/tikz/fig_overview.tex && cp figures_src/tikz/fig_overview.pdf manuscript/figures/fig_overview.pdf
$LOCAL_PATH manuscript main
cp manuscript/main.pdf BlockSys2027_injection.pdf
$LOCAL_PATH supplementary supplement
pdftotext BlockSys2027_injection.pdf - | grep -c "TBD" | xargs -I{} echo "TBD occurrences in PDF: {}"
pdftotext supplementary/supplement.pdf - | grep -c "TBD" | xargs -I{} echo "TBD occurrences in supplement: {}"
grep -E "Warning: (Citation|Reference).*undefined" manuscript/main.log supplementary/supplement.log | sort -u || true
grep -E '\\defres\{[^}]*\}\{\}' manuscript/numbers.tex && echo "EMPTY KEYS FOUND" || echo "no empty keys"
S=$LOCAL_PATH
python3 $S/pagefill.py manuscript/main.pdf --limit 14 || true
python3 $S/figwords.py manuscript/figures/fig_overview.pdf || true
python3 $S/figwords.py --plot manuscript/figures/fig_final.pdf || true
for f in manuscript/main.pdf supplementary/supplement.pdf; do echo "$f $(pdfinfo $f | grep 'Page size')"; done
echo "overfull: main $(grep -c Overfull manuscript/main.log), supplement $(grep -c Overfull supplementary/supplement.log)"
