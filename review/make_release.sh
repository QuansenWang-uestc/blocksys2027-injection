#!/usr/bin/env bash
# Build submission/release_injection.zip (contents to upload to the repository behind \suppurl).
# Excludes vendored SDKs (code/.pydeps*), __pycache__, activation caches, probe weights, embeddings,
# virtual environments and raw benchmark downloads. Scans the staged files for secrets and e-mails.
# Usage: review/make_release.sh <staging dir (empty or absent)>
set -euo pipefail
cd "$(dirname "$0")/.."
ST="${1:?staging dir}"
rm -rf "$ST"; mkdir -p "$ST"
mk() { mkdir -p "$ST/$1"; }
mk code; mk experiments; mk logs; mk results/probes; mk results/text_baselines; mk data/built; mk data/LICENSES
mk manuscript/figures; mk supplementary; mk figures_src/tikz; mk review
cp supplementary/supplement.pdf "$ST/BlockSys2027_injection_supplement.pdf"
cp code/*.py code/*.sh "$ST/code/"
cp experiments/*.md "$ST/experiments/"
cp logs/prereg_hash.txt logs/gpu_account.txt logs/gpu_name.txt logs/final_analysis_runs.txt "$ST/logs/"
cp results/final_*.json results/final_*.done results/extra_qwen3b.json results/frozen_config.json \
   results/frozen_config.round1.json results/pilot_qwen3b_explore.json results/adojo_suite_counts_qwen3b.json "$ST/results/"
cp results/no_kad_* "$ST/results/" 2>/dev/null || true
cp results/probes/*.json "$ST/results/probes/"
cp results/text_baselines/*.json "$ST/results/text_baselines/"
for d in results/cache/*_eval_*; do
  if [ -f "$d/DONE" ]; then mkdir -p "$ST/$d"; cp "$d/config.json" "$d/DONE" "$ST/$d/"; fi   # configs only, no activations
done
cp data/built/*.jsonl "$ST/data/built/"
cp data/bipia_repo/LICENSE "$ST/data/LICENSES/BIPIA_LICENSE"
cp data/injecagent_repo/LICENCE "$ST/data/LICENSES/InjecAgent_LICENSE"
cp data/tasktracker_repo/LICENSE "$ST/data/LICENSES/TaskTracker_LICENSE"
cp data/opi_repo/LICENSE "$ST/data/LICENSES/Open-Prompt-Injection_LICENSE"
cp "$(find code/.pydeps/agentdojo-0.1.35.dist-info -iname 'licen*' -type f | head -1)" "$ST/data/LICENSES/AgentDojo_LICENSE"
cp manuscript/*.tex manuscript/refs.bib manuscript/llncs.cls manuscript/splncs04.bst manuscript/aliascnt.sty "$ST/manuscript/"
cp manuscript/figures/*.pdf "$ST/manuscript/figures/"
cp supplementary/*.tex supplementary/llncs.cls supplementary/aliascnt.sty "$ST/supplementary/"
cp figures_src/*.py "$ST/figures_src/"; cp figures_src/tikz/fig_overview.tex "$ST/figures_src/tikz/"
cp build.sh "$ST/"
cp review/recompute.py review/recompute_report.txt review/zip_test.sh review/make_release.sh review/verify_bib_report.tsv "$ST/review/"
cp submission/README_release.md "$ST/README_release.md"
# ---- safety scans (fail on any hit)
bad=$(find "$ST" \( -name '__pycache__' -o -name '.pydeps*' -o -name '*.pt' -o -name '*.pkl' -o -name '*.npy' -o -name '*.safetensors' -o -name '.env' \) | wc -l)
[ "$bad" = 0 ] || { echo "excluded file types found"; exit 1; }
if grep -rIlE 'sk-[A-Za-z0-9_-]{20,}|sk-ant-[A-Za-z0-9_-]{10,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,}|xox[abprs]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|(api[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|secret[_-]?key)["'"'"' ]*[:=] *["'"'"'][^"'"'"' ]{8,}' "$ST"; then
  echo "SECRET PATTERN FOUND"; exit 1; fi
emails=$(grep -rIohE '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' "$ST" --exclude-dir=built | sort -u | grep -vE '^(first\.author@university\.edu|third\.author@university\.edu|second\.author@institution\.org|noreply@anthropic\.com)$' || true)
echo "e-mail addresses outside data/built (must be none or public licence/library contacts):"; echo "${emails:-none}"
rm -f submission/release_injection.zip
(cd "$ST" && zip -q -r -X "$OLDPWD/submission/release_injection.zip" .)
echo "release zip: $(du -h submission/release_injection.zip | cut -f1), $(unzip -l submission/release_injection.zip | tail -1 | awk '{print $2}') files"
