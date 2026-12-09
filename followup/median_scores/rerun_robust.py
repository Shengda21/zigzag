"""Run zz_robust.analyse_run with median-over-paraphrase cell scores (median_models.py).

Usage, from the repository root:
  python followup/median_scores/rerun_robust.py LINE RUNS_DIR DESIGN OUT_DIR [--only a,b] [--boot 1000 --perm 1000 --seed 20260924]

LINE, RUNS_DIR, DESIGN and the options are those of crosslingual/code/zz_robust.py; paths are relative to the
repository root.  Each run gives OUT_DIR/<run>.robust.json in the format of zz_robust.py.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import median_models  # noqa: E402

REPO = median_models.REPO
ZR = median_models.patch()

ap = argparse.ArgumentParser()
ap.add_argument('line')
ap.add_argument('runs')
ap.add_argument('design')
ap.add_argument('out')
ap.add_argument('--only', default='')
ap.add_argument('--boot', type=int, default=1000)
ap.add_argument('--perm', type=int, default=1000)
ap.add_argument('--seed', type=int, default=20260924)
ap.add_argument('--time-scale', type=int, default=0)
a = ap.parse_args()

runs = sorted(d for d in (REPO / a.runs).iterdir() if d.is_dir() and any(d.glob('eval_*.jsonl*')))
if a.only:
    keep = set(a.only.split(','))
    runs = [d for d in runs if d.name in keep]
out = REPO / a.out
out.mkdir(parents=True, exist_ok=True)
for d in runs:
    res = ZR.analyse_run((str(d), str(REPO / a.design), a.line, a.boot, a.perm, a.seed, a.time_scale))
    res['design'] = Path(a.design).as_posix()
    res['score_aggregation'] = 'median over prompt paraphrases, Eq. (3.3)'
    (out / (d.name + '.robust.json')).write_text(json.dumps(res, indent=1), encoding='utf8')
    print(d.name, 'done', res['seconds'], 's', flush=True)
