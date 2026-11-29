#!/usr/bin/env bash
# Rebuild numbers, figures and the PDF from the stored result files (no GPU needed).
set -e
cd "$(dirname "$0")"
PY=/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python
PLOT=/home/zyc/auto/research/_shared/venv/bin/python
$PY code/write_numbers.py
$PLOT figures_src/make_figures.py
/home/zyc/auto/research/_shared/texbuild.sh manuscript main
cp manuscript/main.pdf BlockSys2027_injection.pdf
/home/zyc/auto/research/_shared/texbuild.sh supplementary supplement
# checks: no TBD, no undefined references, no empty keys
if grep -q "TBD" manuscript/main.log 2>/dev/null; then echo "WARN: TBD in log"; fi
pdftotext BlockSys2027_injection.pdf - | grep -c "TBD" | xargs -I{} echo "TBD occurrences in PDF: {}"
grep -E "Warning: (Citation|Reference).*undefined" manuscript/main.log | sort -u || true
grep -E '\\defres\{[^}]*\}\{\}' manuscript/numbers.tex && echo "EMPTY KEYS FOUND" || echo "no empty keys"
pdfinfo BlockSys2027_injection.pdf | grep Pages
S=/home/zyc/auto/research/_shared
python3 $S/pagefill.py manuscript/main.pdf --limit 14 || true
python3 $S/figwords.py manuscript/figures/fig_overview.pdf manuscript/figures/fig_example.pdf || true
python3 $S/figwords.py --plot manuscript/figures/fig_suffix.pdf manuscript/figures/fig_ablation.pdf manuscript/figures/fig_position_length.pdf || true
echo "overfull: main $(grep -c Overfull manuscript/main.log), supplement $(grep -c Overfull supplementary/supplement.log)"
