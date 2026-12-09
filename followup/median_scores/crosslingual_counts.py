"""Cross-lingual counts (Section 4.4) from the archived pooled trajectories and from median-over-paraphrase scores.

Counts at theta = 0.8 over the eight arms: transitions at which the number of cells changes, those that leave
(beta_0, beta_1) unchanged (increases / decreases), whether every such decrease removes only Chinese or
both-language cells, the final cell counts, and the step from which every arm keeps (1, 0).
The median of a cell is taken over paraphrases 0 and 1 of each language (the main templates).  The pooled
recomputation is checked against analysis.json.  The median trajectories are written to OUT (default
followup/median_scores/outputs/crosslingual) in the layout of analysis.json.

Usage, from the repository root:  python followup/median_scores/crosslingual_counts.py [OUT]
"""
import sys, os, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'outputs', 'crosslingual')
sys.path.insert(0, os.path.join(REPO, 'crosslingual', 'code'))
import zz_analyze as ZA   # noqa: E402
import cw_zigzag as CW    # noqa: E402

cx = CW.crosslingual_complex()

def counts(trajs, label):
    changes = same = inc = dec = 0
    dec_only_zhI = True
    finals, reach = [], []
    for name, (steps, tr) in sorted(trajs.items()):
        W, B = [], []
        masks = []
        for i in range(len(steps)):
            m = cx.mask_from_scores({c: tr[c][i] for c in cx.names}, .8)
            masks.append(m)
            W.append(len(cx.cells_in(m)))
            B.append(tuple((cx.betti(m) + [0, 0])[:2]))
        for i in range(len(steps) - 1):
            if W[i + 1] != W[i]:
                changes += 1
                if B[i + 1] == B[i]:
                    same += 1
                    if W[i + 1] > W[i]:
                        inc += 1
                    else:
                        dec += 1
                        removed = set(cx.cells_in(masks[i])) - set(cx.cells_in(masks[i + 1]))
                        if not all(c.endswith('@zh') or c.endswith('@I') for c in removed):
                            dec_only_zhI = False
        finals.append(W[-1])
        # first step from which (beta_0, beta_1) = (1, 0) holds to the end
        k = len(steps)
        while k > 0 and B[k - 1] == (1, 0):
            k -= 1
        reach.append(steps[k] if k < len(steps) else None)
        endB = B[-1]
    print(f'{label}: changes {changes}, Betti-unchanged {same} ({inc} increases, {dec} decreases), '
          f'decreases remove only zh/@I cells: {dec_only_zhI}; final cell counts {min(finals)}..{max(finals)}; '
          f'(1,0) held from steps {reach}')

pooled, median = {}, {}
for f in sorted(glob.glob(os.path.join(REPO, 'cloud_return_20260923/analysis/crosslingual/world50*/analysis.json'))):
    a = json.load(open(f, encoding='utf8'))
    pooled[os.path.basename(os.path.dirname(f))] = (a['steps'], a['trajectory'])
counts(pooled, 'pooled (analysis.json)')

for rd in sorted(d for d in glob.glob(os.path.join(REPO, 'cloud_return_20260923/crosslingual/runs/world50*')) if os.path.isdir(d)):
    name = os.path.basename(rd)
    evals = ZA.load_run(rd)
    steps = sorted(evals)
    tr = {c: [] for c in cx.names}
    tr_pool = {c: [] for c in cx.names}
    for s in steps:
        per = [ZA.cells_crosslingual(evals[s], templates={'en': (p,), 'zh': (p,), 'ru': (p,), 'ja': (p,)}) for p in (0, 1)]
        pool = ZA.cells_crosslingual(evals[s])
        for c in cx.names:
            tr[c].append(float(np.median([x[c] for x in per])))
            tr_pool[c].append(pool[c])
    # the pooled recomputation must reproduce analysis.json
    st0, tr0 = pooled[name]
    assert st0 == steps, name
    dev = max(abs(tr_pool[c][i] - tr0[c][i]) for c in cx.names for i in range(len(steps)))
    assert dev < 1e-9, (name, dev)
    median[name] = (steps, tr)
    os.makedirs(os.path.join(OUT, name), exist_ok=True)
    json.dump(dict(run=name, steps=steps, trajectory=tr, score_aggregation='median over prompt paraphrases'),
              open(os.path.join(OUT, name, 'analysis.json'), 'w', encoding='utf8'))
counts(median, 'median over paraphrases')
