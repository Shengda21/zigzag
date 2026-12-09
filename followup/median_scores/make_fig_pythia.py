"""Draw the Pythia figure (manuscript Figure S5) from the median-score outputs with fig_pythia() of
paper_scripts/make_figures.py, writing fig_pythia.pdf and fig_pythia.png to OUT_DIR (default outputs/).

Usage, from the repository root:  python followup/median_scores/make_fig_pythia.py [OUT_DIR]
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'outputs'
out_dir.mkdir(parents=True, exist_ok=True)
os.environ['ZZ_PYTHIA_ROBUST'] = str(HERE / 'outputs' / 'pythia_runs_55' / 'pythia-1.4b.robust.json')
os.environ['ZZ_PYTHIA_H0_JSON'] = str(HERE / 'outputs' / 'pythia_h0_bars_55.json')

src = (REPO / 'paper_scripts' / 'make_figures.py').read_text(encoding='utf8')
old_out = "OUT = HERE / 'figures'"
assert src.count(old_out) == 1
src = src.replace(old_out, 'OUT = Path(%r)' % str(out_dir))
src = src.split("if __name__ == '__main__':")[0]
g = {'__name__': 'make_figures_median', '__file__': str(REPO / 'paper_scripts' / 'make_figures.py')}
exec(compile(src, str(REPO / 'paper_scripts' / 'make_figures.py'), 'exec'), g)
g['fig_pythia']()
print('written fig_pythia.pdf and fig_pythia.png')
