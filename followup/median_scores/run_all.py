"""Recompute every analysis of the manuscript that depends on paraphrased prompts with median-over-paraphrase cell
scores, writing all results to followup/median_scores/outputs.  About 2 hours on a 4-core CPU, most of it in
pythia_h0_bars.py.

Usage, from the repository root:  python followup/median_scores/run_all.py [STEP ...]
Steps: check grokking pythia55 pythia33 crosslingual pythia_h0 numbers figure details compare (default: all, in order).
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / 'outputs'
PY = sys.executable
O = 'followup/median_scores/outputs'
STEPS = {
    'check': ([PY, HERE / 'check_scores.py'], 'score_check.txt'),
    'grokking': ([PY, HERE / 'rerun_robust.py', 'grok', 'cloud_return_round2/grokking/runs_confirm',
                  'grokking/data/MODP/world705/COMPLEX.json', O + '/grokking_confirm_posthoc'], 'grokking.log'),
    'pythia55': ([PY, HERE / 'rerun_robust.py', 'public', 'cloud_return_round5/public_ckpt/runs_merged',
                  'public_ckpt/spec/COMPLEX.json', O + '/pythia_runs_55'], 'pythia55.log'),
    'pythia33': ([PY, HERE / 'rerun_robust.py', 'public', 'cloud_return_round4/public_ckpt/runs',
                  'public_ckpt/spec/COMPLEX.json', O + '/pythia_runs_33'], 'pythia33.log'),
    'crosslingual': ([PY, HERE / 'crosslingual_counts.py'], 'crosslingual_counts.txt'),
    'pythia_h0': ([PY, HERE / 'pythia_h0_bars.py'], 'pythia_h0_bars.log'),
    'numbers': ([PY, REPO / 'paper_scripts' / 'fill_pythia_numbers.py', OUT / 'pythia_runs_55' / 'pythia-1.4b.robust.json',
                 OUT / 'pythia_h0_bars_55.json', OUT / 'pythia_numbers.tex'], 'pythia_numbers.log'),
    'figure': ([PY, HERE / 'make_fig_pythia.py'], 'figure.log'),
    'details': ([PY, HERE / 'pythia_details.py'], 'pythia_details.txt'),
    'compare': ([PY, HERE / 'compare_results.py'], 'comparison.txt'),
}
CRLF, LF = bytes([13, 10]), bytes([10])

OUT.mkdir(exist_ok=True)
for name in sys.argv[1:] or list(STEPS):
    cmd, log = STEPS[name]
    print('==', name, flush=True)
    with open(OUT / log, 'w', encoding='utf8', newline='\n') as f:
        subprocess.run([str(c) for c in cmd], cwd=REPO, stdout=f, stderr=subprocess.STDOUT, check=True)
    (OUT / log).write_bytes((OUT / log).read_bytes().replace(CRLF, LF))  # child processes write CRLF on Windows
    print((OUT / log).read_text(encoding='utf8')[-1500:], flush=True)
