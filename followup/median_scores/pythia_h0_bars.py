"""Degree-zero barcodes of the 55-checkpoint Pythia run at theta = 0.6 (union zigzag and historical union) with
median-over-paraphrase scores: runs paper_sec4/pythia_h0_bars.py unchanged (B = 1000, seed 20260925) with the
score model of median_models.py.  About one hour on one CPU core.

Usage, from the repository root:  python followup/median_scores/pythia_h0_bars.py [OUT_JSON]
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import median_models  # noqa: E402

median_models.patch()
REPO = str(median_models.REPO)
os.environ['ZZ_PYTHIA_RUN'] = os.path.join(REPO, 'cloud_return_round5', 'public_ckpt', 'runs_merged', 'pythia-1.4b')
os.environ['ZZ_PYTHIA_H0_OUT'] = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'outputs', 'pythia_h0_bars_55.json')
script = os.path.join(REPO, 'paper_sec4', 'pythia_h0_bars.py')
sys.argv = [script]
runpy.run_path(script, run_name='__main__')
