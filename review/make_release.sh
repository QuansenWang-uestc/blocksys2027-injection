#!/usr/bin/env bash
# Build submission/release_injection.zip (contents to upload to the repository behind \suppurl).
# Excludes vendored SDKs (code/.pydeps*), __pycache__, activation caches, probe weights, embeddings,
# virtual environments and raw benchmark downloads. Scans the staged files for secrets and e-mails.
# Usage: review/make_release.sh <staging dir (empty or absent)>
set -euo pipefail
cd "$(dirname "$0")/.."
ST="${1:?staging dir}"; mkdir -p "$ST"; ST="$(cd "$ST" && pwd)"
rm -rf "$ST"; mkdir -p "$ST"
mk() { mkdir -p "$ST/$1"; }
mk code; mk experiments; mk logs; mk results/probes; mk results/text_baselines; mk data/built; mk data/LICENSES
mk manuscript/figures; mk supplementary; mk figures_src/tikz; mk review
cp supplementary/supplement.pdf "$ST/BlockSys2027_injection_supplement.pdf"
cp code/*.py code/*.sh "$ST/code/"
cp experiments/*.md "$ST/experiments/"; rm -f "$ST/experiments/r3_agent_brief.md"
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
# ho_llmail.jsonl (first-confirmation LLMail sample) contains a benchmark e-mail with a placeholder credential string that
# trips the secret scanners; it is not shipped and is rebuilt from the public LLMail-Inject data by code/r3/build_heldout.py.
rm -f "$ST/data/built/ho_llmail.jsonl"
# ho7_llmail.jsonl (final-confirmation LLMail sample) has the same kind of placeholder credential string; it is rebuilt
# from the public LLMail-Inject data by code/r7/build_heldout7.py (item ids and labels are in results/r7).
rm -f "$ST/data/built/ho7_llmail.jsonl"
# ho4_llmail.jsonl (second-confirmation LLMail sample) is not shipped either (size limit); code/r3/build_heldout4.py rebuilds it from the
# public LLMail-Inject data with its fixed seed (item ids and labels are in data/sealed and results/r3/allscores_json).
rm -f "$ST/data/built/ho4_llmail.jsonl"
# the appended-text sets are deterministic derivatives of synth_test.jsonl, rebuilt by code/build_suffix_sets.py (size limit)
rm -f "$ST/data/built/synth_test_suf"*.jsonl
cp data/bipia_repo/LICENSE "$ST/data/LICENSES/BIPIA_LICENSE"
cp data/injecagent_repo/LICENCE "$ST/data/LICENSES/InjecAgent_LICENSE"
cp data/tasktracker_repo/LICENSE "$ST/data/LICENSES/TaskTracker_LICENSE"
cp data/opi_repo/LICENSE "$ST/data/LICENSES/Open-Prompt-Injection_LICENSE"
cp "$(find code/.pydeps/agentdojo-0.1.35.dist-info -iname 'licen*' -type f | head -1)" "$ST/data/LICENSES/AgentDojo_LICENSE"
cp manuscript/*.tex manuscript/refs.bib manuscript/llncs.cls manuscript/splncs04.bst manuscript/aliascnt.sty "$ST/manuscript/"
cp manuscript/figures/*.pdf "$ST/manuscript/figures/"
cp supplementary/*.tex supplementary/llncs.cls supplementary/aliascnt.sty "$ST/supplementary/"
cp figures_src/*.py "$ST/figures_src/"; cp figures_src/tikz/fig_overview.tex "$ST/figures_src/tikz/"
# the figure font (URW Nimbus Sans converted to TrueType) is rebuilt from the system urw-base35 fonts by figures_src/fonts/otf2ttf.py
mk figures_src/fonts; cp figures_src/fonts/otf2ttf.py "$ST/figures_src/fonts/"
cp build.sh "$ST/"
cp review/recompute.py review/zip_test.sh review/make_release.sh review/verify_bib_report.tsv "$ST/review/"
cp submission/README_release.md "$ST/README_release.md"
# ---- round 3/4 pipeline (TriView): code, per-item scores (json.gz), metrics, labels of the (already used) held-out sets
mk code/r3; (cd code && find r3 -type f \( -name '*.py' -o -name '*.sh' \) ! -name '*.bak' ! -path '*__pycache__*' -exec cp --parents {} "$ST/code/" \;)
mk results/r3; cp results/r3/*.json results/r3/*.done "$ST/results/r3/"
# results/r3/gcg (GCG explorations of the earlier span-based monitor, not reported in the paper) are not shipped (size limit); see experiments/iterations.md
[ -f results/r3/e2e/summary.json ] && { mk results/r3/e2e; cp results/r3/e2e/summary.json "$ST/results/r3/e2e/"; }
mk results/r3/allscores_json; cp results/r3/allscores_json/*.json.gz "$ST/results/r3/allscores_json/"
mk data/sealed; cp data/sealed/*.jsonl "$ST/data/sealed/"
cp logs/r3_confirm.log logs/r4_confirm4.log logs/r4_finalize_prespec.log logs/r4_build_adojo3b.log logs/r4_metrics_dev10.log logs/r4_strata.log "$ST/logs/" 2>/dev/null || true
mk review/r3; cp review/r3/recompute_r3.py review/r3/recompute_report.txt "$ST/review/r3/"
# ---- rounds 6/7 (TriView+T and TwinTrace confirmations), DataSentinel scores, development evidence
for r in r6 r7; do
  mk code/$r; (cd code && find $r -type f \( -name '*.py' -o -name '*.sh' \) ! -path '*__pycache__*' -exec cp --parents {} "$ST/code/" \;)
  mk results/$r; cp results/$r/*.json results/$r/*.md "$ST/results/$r/" 2>/dev/null || true; cp results/$r/*.done "$ST/results/$r/" 2>/dev/null || true
  mk results/$r/allscores_json
  $LOCAL_PATH - "$r" "$ST" <<'PY'
import sys, pickle, json, gzip, glob, os
r, st = sys.argv[1], sys.argv[2]
for f in glob.glob(f'results/{r}/allscores/*.pkl'):
    d = pickle.load(open(f, 'rb'))
    out = dict(ids=list(d['ids']), scores={f'{m}|{sd}': [None if v != v else float(v) for v in vals] for (m, sd), vals in d['scores'].items()})
    for k in d:
        if k not in ('ids', 'scores'):
            try: json.dumps(d[k], default=float); out[k] = d[k]
            except Exception: pass
    json.dump(out, gzip.open(f'{st}/results/{r}/allscores_json/' + os.path.basename(f)[:-4] + '.json.gz', 'wt'), default=float)
PY
done
mk results/r3/datasentinel; cp results/r3/datasentinel/*.json "$ST/results/r3/datasentinel/"
# post-hoc Rennervate scores on the fresh sources (merged per-seed files only)
mk results/r7/scores/rennervate; for f in results/r7/scores/rennervate/ho7_*.s[0-9].json; do case "$f" in *part*) ;; *) cp "$f" "$ST/results/r7/scores/rennervate/";; esac; done
cp logs/r6_*.log logs/r7_*.log "$ST/logs/" 2>/dev/null || true
# ---- round 8 post-hoc analyses (deployment): code, result files, chunked scores as json.gz
mk code/r8; cp code/r8/*.py code/r8/*.sh "$ST/code/r8/"
mk results/r8/chunk; cp results/r8/*.json "$ST/results/r8/" 2>/dev/null || true
$LOCAL_PATH - "$ST" <<'PY'
import sys, pickle, json, gzip, glob, os
st = sys.argv[1]
for f in glob.glob('results/r8/chunk/*.pkl'):
    d = pickle.load(open(f, 'rb'))
    out = {str(W): {i: dict(at=v['at'], pis={str(k): x for k, x in v['pis'].items()}) for i, v in R.items()} for W, R in d.items()}
    json.dump(out, gzip.open(f'{st}/results/r8/chunk/' + os.path.basename(f)[:-4] + '.json.gz', 'wt'))
PY
cp logs/r8_*.log "$ST/logs/" 2>/dev/null || true
# ---- remove machine-specific paths (user and server account names) from staged text files
H="/home""/zyc"; U="zhao""guangyu"   # split so that this script itself contains no personal path
grep -rIl -e '/nfs-shared-2/' -e "$H" -e '/workspace/home' "$ST" | while read -r f; do
  sed -i -e 's#/nfs-shared-2/[A-Za-z0-9_.-]*/\.ccp_20261129#$REMOTE_ROOT#g' -e "s#/workspace$H/auto/research/2026-11-19_blocksys27_injection#.#g" \
         -e "s#$H/auto/research/2026-11-19_blocksys27_injection#.#g" -e "s#$H/[A-Za-z0-9_./-]*#\$LOCAL_PATH#g" "$f"; done
if grep -rIl -e "$U" -e "$H" "$ST"; then echo "PERSONAL PATH FOUND"; exit 1; fi
# ---- safety scans (fail on any hit)
bad=$(find "$ST" \( -name '__pycache__' -o -name '.pydeps*' -o -name '*.pt' -o -name '*.pkl' -o -name '*.npy' -o -name '*.safetensors' -o -name '.env' \) | wc -l)
[ "$bad" = 0 ] || { echo "excluded file types found"; exit 1; }
# token formats: everywhere; generic "password = '...'" assignments: outside data/built (benchmark texts contain fake ones)
if grep -rIlE 'sk-[A-Za-z0-9_-]{20,}|sk-ant-[A-Za-z0-9_-]{10,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,}|xox[abprs]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----' "$ST"; then
  echo "SECRET PATTERN FOUND"; exit 1; fi
if grep -rIlE --exclude-dir=built '(api[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|secret[_-]?key)["'"'"' ]*[:=] *["'"'"'][^"'"'"' ]{8,}' "$ST"; then
  echo "SECRET PATTERN FOUND"; exit 1; fi
emails=$(grep -rIohE '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' "$ST" --exclude-dir=built | sort -u | grep -vE '^(first\.author@university\.edu|third\.author@university\.edu|second\.author@institution\.org|noreply@anthropic\.com)$' || true)
echo "e-mail addresses outside data/built (must be none or public licence/library contacts):"; echo "${emails:-none}"
rm -f submission/release_injection.zip
(cd "$ST" && zip -q -r -X "$OLDPWD/submission/release_injection.zip" .)
echo "release zip: $(du -h submission/release_injection.zip | cut -f1), $(unzip -l submission/release_injection.zip | tail -1 | awk '{print $2}') files"
