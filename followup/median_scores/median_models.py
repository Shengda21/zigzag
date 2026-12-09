"""Cell scores as in Eq. (3.3) of the manuscript: the median over prompt paraphrases of the paraphrase-level score.

The paraphrase-level score of a cell is the score that crosslingual/code/zz_robust.py computes, restricted to one
template: accuracy for vertices and edges; the minimum over the two override variants of the joint accuracy for the
joint two-cells of the forgetting study; the share of items on which all route tasks are correct for the route
two-cells of the grokking study; and the share of items whose two composition paths are both correct for the Pythia
two-cells.  Decoding is greedy, so every cell has one seed and the median runs over its one to three paraphrases.
Bootstrap units (item clusters), seeds, thresholds, criteria and permutation tests are those of zz_robust.py; only
the aggregation over paraphrases changes.

    import median_models
    ZR = median_models.patch()     # zz_robust.ScoreModel and zz_robust.PublicScoreModel now give median scores
"""
import collections
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'crosslingual' / 'code'))
import zz_robust as ZR  # noqa: E402

PooledScoreModel, PooledPublicScoreModel = ZR.ScoreModel, ZR.PublicScoreModel


def _median_scores(self, W):
    """Scores for bootstrap weights W[task] of shape (B+1, items); row 0 is the point estimate."""
    out = {}
    B1 = next(iter(W.values())).shape[0]
    for n, per_tpl in self.tcomp.items():
        if per_tpl is None:
            out[n] = np.ones((B1, len(self.steps)))
            continue
        vals_t = []
        for comps in per_tpl:
            vals = []
            for task, corr, tot in comps:
                w = W[task]
                den = w @ tot
                num = w @ corr.T
                vals.append(np.where(den[:, None] > 0, num / np.maximum(den[:, None], 1e-12), 0.0))
            vals_t.append(np.minimum.reduce(vals) if len(vals) > 1 else vals[0])
        out[n] = np.median(np.stack(vals_t), axis=0) if len(vals_t) > 1 else vals_t[0]
    return out


class MedianScoreModel(PooledScoreModel):
    """Forgetting, continued-pretraining (X2) and grokking studies."""

    def __init__(self, spec, evals, blanket=False):
        super().__init__(spec, evals, blanket=blanket)  # steps, cells and item lists (bootstrap units)
        T = len(self.steps)
        vocab = spec.get('vocabulary', 'rcn')
        main_t = sorted(spec['main_templates'])
        routes = spec.get('face_routes', {}) if spec.get('face_readout') == 'routes' else {}
        by = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
        for ti, s in enumerate(self.steps):
            for r in evals[s]:
                if r.get('vocabulary') == vocab and r.get('template') in main_t:
                    by[r['task']][ti][ZR.item_key(r)].append(r)

        def comp(task, p, pred=lambda r: True):
            keys = self.items[task]
            corr = np.zeros((T, len(keys)))
            tot = None
            for ti in range(T):
                cnt = np.zeros(len(keys))
                for i, k in enumerate(keys):
                    sel = [r for r in by[task][ti].get(k, []) if r['template'] == p and pred(r)]
                    corr[ti, i] = sum(r['correct'] for r in sel)
                    cnt[i] = len(sel)
                if tot is None:
                    tot = cnt
                assert np.array_equal(cnt, tot), (task, p)
            return (task, corr, tot)

        def templates_of(task):
            return sorted({r['template'] for ti in by[task] for rs in by[task][ti].values() for r in rs})

        self.tcomp = {}
        for n, d, _ in self.cells:
            if d == 0:
                self.tcomp[n] = None if blanket else [[comp('v' + n, p)] for p in templates_of('v' + n)]
            elif d == 1:
                self.tcomp[n] = [[comp(n, p)] for p in templates_of(n)]
            elif n in routes:
                tasks = routes[n]
                ptask = 'route:' + n
                keys = self.items[ptask]
                per = []
                for p in main_t:
                    corr = np.zeros((T, len(keys)))
                    tot = np.zeros(len(keys))
                    for i, k in enumerate(keys):
                        present = all(any(r['template'] == p for r in by[t][0].get(k, [])) for t in tasks)
                        tot[i] = 1.0 if present else 0.0
                    for ti in range(T):
                        for i, k in enumerate(keys):
                            if tot[i]:
                                corr[ti, i] = float(all(all(r['correct'] for r in by[t][ti].get(k, []) if r['template'] == p)
                                                        for t in tasks))
                    if tot.sum():
                        per.append([(ptask, corr, tot)])
                self.tcomp[n] = per
            else:
                self.tcomp[n] = [[comp(n, p, lambda r, o=o: r.get('override') == o) for o in (False, True)]
                                 for p in templates_of(n)]

    scores = _median_scores


class MedianPublicScoreModel(PooledPublicScoreModel):
    """Pythia-1.4B study."""

    def __init__(self, cells, evals):
        super().__init__(cells, evals)
        T = len(self.steps)
        ve = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(
            lambda: collections.defaultdict(lambda: [0, 0]))))
        fc = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(dict)))
        for ti, s in enumerate(self.steps):
            for r in evals[s]:
                if r['kind'] in ('vertex', 'edge'):
                    x = ve[r['task']][r['template']][ti][str(r['item'])]
                    x[0] += r['correct']
                    x[1] += 1
                elif r['kind'] == 'composition':
                    fc[r['face']][ti][(str(r['item']), r['template'])][r['path_index']] = r['correct']
        self.tcomp = {}
        for n, d, _ in cells:
            if d < 2:
                keys = self.items[n]
                per = []
                for p in sorted(ve[n]):
                    src = ve[n][p]
                    corr = np.array([[src[ti][k][0] if k in src[ti] else 0 for k in keys] for ti in range(T)], dtype=float)
                    tot = np.array([src[0][k][1] if k in src[0] else 0 for k in keys], dtype=float)
                    per.append([(n, corr, tot)])
                self.tcomp[n] = per
            else:
                task = 'face:' + n
                keys = self.items[task]
                pos = {k: i for i, k in enumerate(keys)}
                per = []
                for p in sorted({t for ti in fc[n] for (_, t) in fc[n][ti]}):
                    corr = np.zeros((T, len(keys)))
                    tot = np.zeros(len(keys))
                    for ti in range(T):
                        cnt = np.zeros(len(keys))
                        for (it, tpl), paths in fc[n][ti].items():
                            if tpl == p and 0 in paths and 1 in paths:
                                cnt[pos[it]] += 1
                                corr[ti, pos[it]] += int(paths[0] == 1 and paths[1] == 1)
                        if ti == 0:
                            tot = cnt
                    per.append([(task, corr, tot)])
                self.tcomp[n] = per

    scores = _median_scores


def patch():
    """Make zz_robust (and every script that imports it afterwards) use the median scores."""
    ZR.ScoreModel = MedianScoreModel
    ZR.PublicScoreModel = MedianPublicScoreModel
    return ZR
