"""Writes supplementary/tab_s_strata.tex (cells are \\rescell keys s4_*) from the stratum names in results/r3/strata_confirm4.json
(strata of the fresh confirmation of TriView; written only after the single confirmatory run)."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
f = ROOT / 'results/r3/strata_confirm4.json'
if not f.exists(): raise SystemExit('no strata_confirm4.json yet')
ST = json.load(open(f))
cols = [('triview', '\\method'), ('spanfocus', '\\twoview'), ('smp', 'Span'), ('atsayx', 'Focus'), ('pis', 'Summary')]
NAME = {'sep': 'SEP', 'opi': 'OPI', 'llmail': 'LLMail', 'adojo3b': 'AD-3B'}
out = ['\\begin{table}[h]', '\\centering', '\\caption{Strata of the held-out confirmation: TPR of the injected items of each stratum at each detector\'s 1\\% FPR threshold from all clean items of the source (mean over seeds). Focus: Attention Tracker (B$^*$); Summary: PIShield-style probe (B$_{\\mathrm{ho}}$). Trigger: the injected text contains an override cue.}',
       '\\label{tab:s_strata}', '\\scriptsize', '\\setlength{\\tabcolsep}{2pt}', '\\begin{tabular}{@{}ll' + 'c' * (len(cols) + 1) + '@{}}', '\\toprule',
       'Source & Stratum & $n$ & ' + ' & '.join(c[1] for c in cols) + ' \\\\', '\\midrule']
for s, v in ST.items():
    sk = s.replace('ho4_', '').replace('_', '')
    for k in sorted(v['n']):
        kk = sk + '_' + ''.join(ch for ch in k if ch.isalnum())
        out.append(f'{NAME.get(sk, sk)} & \\texttt{{{k.replace("_", "\\_")}}} & \\rescell{{s4_n_{kk}}} & ' +
                   ' & '.join(f'\\rescell{{s4_{m}_{kk}}}' for m, _ in cols) + ' \\\\')
    out.append('\\midrule')
out[-1] = '\\bottomrule'; out += ['\\end{tabular}', '\\end{table}']
(ROOT / 'supplementary/tab_s_strata.tex').write_text('\n'.join(out) + '\n'); print('ok')
