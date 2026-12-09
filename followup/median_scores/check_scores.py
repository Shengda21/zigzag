"""Pooled versus median-over-paraphrase cell scores in the five studies with paraphrased prompts.

For every run: the number of paraphrases per cell, whether every item has the same number of rows under every
paraphrase, the largest difference between pooled and median point scores, and the number of capability complexes
that differ (thresholds 0.60, 0.65, ..., 0.90 and the sweep 0.50, 0.51, ..., 0.95).  The median scores are computed
here directly from the evaluation rows and checked against median_models.py.  For the ScoreModel studies the script
also compares pooled and median scores on bootstrap replicates (--boot, seed 20260924).

Usage, from the repository root:  python followup/median_scores/check_scores.py [forget3 x2 grok pythia cross] [--boot 200]
"""
import collections
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import median_models as MM  # noqa: E402

REPO = str(MM.REPO)
ZR = MM.ZR
import zz_analyze as ZA  # noqa: E402
import cw_zigzag as CW  # noqa: E402

args = [x for x in sys.argv[1:] if not x.startswith('--')]
BOOT = int(sys.argv[sys.argv.index('--boot') + 1]) if '--boot' in sys.argv else 200
if '--boot' in sys.argv:
    args.remove(str(BOOT))
GRID = (0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
THETAS = sorted(set([round(x, 2) for x in np.arange(0.50, 0.951, 0.01)] + list(GRID)))


def med(vals):
    return float(np.median(vals)) if vals else 0.0


def acc(rs):
    return sum(r['correct'] for r in rs) / len(rs) if rs else 0.0


def per_template(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[r['template']].append(r)
    return by


def balanced(rows, keyf):
    """every item has the same number of rows under every paraphrase"""
    cnt = collections.defaultdict(collections.Counter)
    for r in rows:
        cnt[keyf(r)][r['template']] += 1
    tpls = {t for c in cnt.values() for t in c}
    return all(len(set(c[t] for t in tpls)) == 1 for c in cnt.values())


def complex_differences(cx, names, T, Sp, Sm):
    mk = ZR.Masker(cx)
    ap = np.array([[Sp[n][t] for t in range(T)] for n in names])
    am = np.array([[Sm[n][t] for t in range(T)] for n in names])
    nd = {th: int(np.sum(mk.masks(ap, th) != mk.masks(am, th))) for th in THETAS}
    return sum(nd[th] for th in GRID), sum(nd.values())


def report(label, cx, names, T, Sp, Sm, Smodel, notes):
    diff = max(abs(Sp[n][t] - Sm[n][t]) for n in names for t in range(T))
    dmodel = max(abs(Smodel[n][t] - Sm[n][t]) for n in names for t in range(T))
    g, s = complex_differences(cx, names, T, Sp, Sm)
    print(f'  {label}: max|pooled-median| {diff:.6f}; differing complexes: grid {g}, sweep and grid {s}; '
          f'max|median_models.py - direct median| {dmodel:.1e}; {notes}', flush=True)


def replicate_check(label, pooled, median):
    W = pooled.weights(BOOT, 20260924)
    a, b = pooled.scores(W), median.scores(W)
    d = max(float(np.max(np.abs(a[n] - b[n]))) for n in a)
    print(f'    {label}: {BOOT} bootstrap replicates, max|pooled-median| {d:.6f}', flush=True)


def score_model_study(spec_path, run_dirs, line):
    spec = json.load(open(os.path.join(REPO, spec_path), encoding='utf8'))
    main_t = set(spec['main_templates'])
    vocab = spec.get('vocabulary', 'rcn')
    routes = spec.get('face_routes', {}) if spec.get('face_readout') == 'routes' else {}
    blanket = spec.get('vertex_present_mode') == 'blanket' or line == 'grok'
    cells = [(n, d, list(b)) for n, d, b in spec['cells']]
    cx = CW.CWComplex(cells)
    names = list(cx.names)
    for rd in run_dirs:
        evals = ZA.load_run(rd)
        pooled = MM.PooledScoreModel(spec, evals, blanket=blanket)
        median = MM.MedianScoreModel(spec, evals, blanket=blanket)
        W1 = {k: np.ones((1, len(v))) for k, v in pooled.items.items()}
        Sp = {n: v[0] for n, v in pooled.scores(W1).items()}
        Smodel = {n: v[0] for n, v in median.scores(W1).items()}
        steps = pooled.steps
        T = len(steps)
        Sm, ntpl, unbalanced = {}, collections.Counter(), set()
        for n, d, _ in cells:
            out = np.zeros(T)
            for ti, s in enumerate(steps):
                rs = [r for r in evals[s] if r.get('vocabulary') == vocab and r.get('template') in main_t]
                sel = []
                if d == 0:
                    if blanket:
                        out[ti] = 1.0
                        continue
                    sel = [r for r in rs if r['task'] == 'v' + n]
                    out[ti] = med([acc(v) for v in per_template(sel).values()])
                elif d == 1:
                    sel = [r for r in rs if r['task'] == n]
                    out[ti] = med([acc(v) for v in per_template(sel).values()])
                elif n in routes:
                    tasks = routes[n]
                    vals = []
                    for p in sorted(main_t):
                        rows_t = collections.defaultdict(list)
                        for r in rs:
                            if r['task'] in tasks and r['template'] == p:
                                rows_t[(r['task'], ZR.item_key(r))].append(r)
                        keys = [set(k for (t, k) in rows_t if t == tt) for tt in tasks]
                        common = set.intersection(*keys) if keys else set()
                        if common:
                            vals.append(sum(all(all(x['correct'] for x in rows_t[(tt, k)]) for tt in tasks)
                                            for k in common) / len(common))
                    out[ti] = med(vals)
                else:
                    sel = [r for r in rs if r['task'] == n]
                    out[ti] = med([min(acc([r for r in v if r.get('override') == o]) for o in (False, True))
                                   for v in per_template(sel).values()])
                if ti == 0 and sel:
                    ntpl[len(per_template(sel))] += 1
                    if not balanced(sel, lambda r: (ZR.item_key(r), r.get('override'))):
                        unbalanced.add(n)
            Sm[n] = out
        report(os.path.basename(rd), cx, names, T, Sp, Sm, Smodel,
               f'cells by number of paraphrases {dict(sorted(ntpl.items()))}, unbalanced cells {sorted(unbalanced)}')
        replicate_check(os.path.basename(rd), pooled, median)


def pythia(spec_path, run_dir):
    spec = json.load(open(os.path.join(REPO, spec_path), encoding='utf8'))
    cells = ([(v, 0, []) for v in spec['vertices']] + [(e['name'], 1, [e['src'], e['dst']]) for e in spec['edges']]
             + [(f['name'], 2, list(f['cycle'])) for f in spec['faces']])
    cx = CW.CWComplex(cells)
    names = list(cx.names)
    evals = ZA.load_run(run_dir)
    pooled = MM.PooledPublicScoreModel(cells, evals)
    median = MM.MedianPublicScoreModel(cells, evals)
    W1 = {k: np.ones((1, len(v))) for k, v in pooled.items.items()}
    Sp = {n: v[0] for n, v in pooled.scores(W1).items()}
    Smodel = {n: v[0] for n, v in median.scores(W1).items()}
    steps = pooled.steps
    T = len(steps)
    Sm, ntpl, unbalanced = {}, collections.Counter(), set()
    for n, d, _ in cells:
        out = np.zeros(T)
        for ti, s in enumerate(steps):
            if d < 2:
                sel = [r for r in evals[s] if r['kind'] in ('vertex', 'edge') and r['task'] == n]
                byp = per_template(sel)
                out[ti] = med([acc(v) for v in byp.values()])
                if ti == 0:
                    ntpl[len(byp)] += 1
                    if not balanced(sel, lambda r: str(r['item'])):
                        unbalanced.add(n)
            else:
                pairs = collections.defaultdict(dict)
                for r in evals[s]:
                    if r['kind'] == 'composition' and r['face'] == n:
                        pairs[(str(r['item']), r['template'])][r['path_index']] = r['correct']
                byp = collections.defaultdict(list)
                for (it, tpl), paths in pairs.items():
                    if 0 in paths and 1 in paths:
                        byp[tpl].append(int(paths[0] == 1 and paths[1] == 1))
                out[ti] = med([sum(v) / len(v) for v in byp.values()])
                if ti == 0:
                    ntpl[len(byp)] += 1
        Sm[n] = out
    report(f'{os.path.basename(run_dir)} ({T} checkpoints)', cx, names, T, Sp, Sm, Smodel,
           f'cells by number of paraphrases {dict(sorted(ntpl.items()))}, cells with unequal item counts {len(unbalanced)}')


def crosslingual(run_dirs):
    for rd in run_dirs:
        evals = ZA.load_run(rd)
        steps = sorted(evals)
        pooled = {s: ZA.cells_crosslingual(evals[s]) for s in steps}
        names = sorted(pooled[steps[0]])
        diff = 0.0
        for s in steps:
            per = [ZA.cells_crosslingual(evals[s], templates={'en': (p,), 'zh': (p,), 'ru': (p,), 'ja': (p,)}) for p in (0, 1)]
            diff = max(diff, max(abs(pooled[s][n] - float(np.median([x[n] for x in per]))) for n in names))
        print(f'  {os.path.basename(rd)}: max|pooled-median| over {len(names)} cells x {len(steps)} checkpoints = {diff:.6f}',
              flush=True)


if __name__ == '__main__':
    which = args or ['forget3', 'x2', 'grok', 'pythia', 'cross']
    R = lambda p: sorted(d for d in glob.glob(os.path.join(REPO, p)) if os.path.isdir(d))  # noqa: E731
    if 'forget3' in which:
        print('forgetting (RCN12_FORGET3), six confirmation arms')
        score_model_study('complex_worlds/data/RCN12_FORGET3/world635/COMPLEX.json',
                          R('cloud_return_round4/complex_worlds/runs/RCN12_FORGET3/world63*_S*'), 'forget3')
    if 'x2' in which:
        print('forgetting, continued-pretraining variant (X2)')
        score_model_study('complex_worlds/data/RCN12_FORGET3_X2/world635/COMPLEX.json',
                          R('cloud_return_round4/complex_worlds/runs/RCN12_FORGET3_X2/world*'), 'forget3')
    if 'grok' in which:
        print('grokking, ten arms')
        score_model_study('grokking/data/MODP/world705/COMPLEX.json', R('cloud_return_round2/grokking/runs_confirm/MODP_*'), 'grok')
    if 'pythia' in which:
        print('Pythia-1.4B, 55 checkpoints')
        pythia('public_ckpt/spec/COMPLEX.json', os.path.join(REPO, 'cloud_return_round5/public_ckpt/runs_merged/pythia-1.4b'))
    if 'cross' in which:
        print('cross-lingual, eight arms (median over paraphrases 0 and 1 of each language)')
        crosslingual(R('cloud_return_20260923/crosslingual/runs/world50*'))
