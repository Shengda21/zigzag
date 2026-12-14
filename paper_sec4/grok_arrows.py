"""Classify the 70 grokking acquisitions (theta = 0.8, 1000-step grid, median scores) by the arrow on which they occur.

Source of Table S1 and of the per-arrow counts in sec:ex-grok (40 merges, 30 triangle closures, 17 of them filled on the
same arrow; 31 arrows, 17 with several operations).  Needs followup/median_scores/outputs/grokking_confirm_posthoc.
Run from the repository root:  python paper_sec4/grok_arrows.py OUT_TEX
Writes the rows of a LaTeX table (arm, step, entering operations with their single-cell class in order of entry,
Betti numbers before/after, H0 kernel rank of the arrow, two-cells entering at the same arrow) and prints totals.
"""
import collections
import glob
import json
import sys

import numpy as np

sys.path.insert(0, 'crosslingual/code')
sys.path.insert(0, 'followup/median_scores')
import median_models  # noqa: E402

ZR = median_models.patch()
import cw_zigzag as CW  # noqa: E402

spec = json.load(open('grokking/data/MODP/world705/COMPLEX.json', encoding='utf8'))
cx = CW.CWComplex([tuple(c) for c in spec['cells']])
names = list(cx.names)
idx = {n: i for i, n in enumerate(names)}
ops = ['P_S', 'P_D', 'P_M', 'P_Q', 'Pn_D', 'Ps_S', 'Pi_Q']
faces = ['f_sub', 'f_comm', 'f_div']
tex = {'P_S': r'$a+b$', 'P_D': r'$a-b$', 'P_M': r'$a\cdot b$', 'P_Q': r'$a/b$', 'Pn_D': r'$a+(-b)$', 'Ps_S': r'$b+a$',
       'Pi_Q': r'$a\cdot b^{-1}$'}
mk = ZR.Masker(cx)
tot = collections.Counter()
per_op = collections.defaultdict(collections.Counter)
lines = []
narrows = nmulti = kersum = 0
late_aux = []
fill_same = 0
for f in sorted(glob.glob('followup/median_scores/outputs/grokking_confirm_posthoc/*.robust.json')):
    g = json.load(open(f, encoding='utf8'))
    arm = g['run'].replace('MODP_world', '').replace('_seed', '/')
    st, sc = g['steps'], g['scores_point']
    arr = np.array([sc[n] for n in names])
    m = mk.masks(arr, 0.8)
    T = len(st)
    birth = {c: next(t for t in range(T - 1) if m[t] >> idx[c] & 1 and m[t + 1] >> idx[c] & 1) for c in ops}
    for t in sorted(set(birth.values())):
        entering = [c for c in ops if birth[c] == t]
        prev, cur = m[t - 1], m[t]
        b0, b1 = cx.betti(prev)[:2], cx.betti(cur)[:2]
        ker = b0[0] - CW.rank(cx.induced(prev, prev | cur, 0))
        newcells = [names[i] for i in range(len(names)) if (cur >> i & 1) and not (prev >> i & 1)]
        other = [c for c in newcells if c not in entering and c not in faces]  # auxiliary edges, re-entering operations
        if other:
            late_aux.append((arm, st[t], other))
        order = other + entering + [x for x in faces if x in newcells]
        cls = {}
        state = prev
        for c in order:
            nxt = state | (1 << idx[c])
            bb, ba = cx.betti(state)[:2], cx.betti(nxt)[:2]
            cls[c] = 'merge' if ba[0] < bb[0] else ('loop' if ba[1] > bb[1] else ('fill' if ba[1] < bb[1] else 'none'))
            state = nxt
        removed = [names[i] for i in range(len(names)) if (prev >> i & 1) and not (cur >> i & 1)]
        assert state == (cur | prev), (arm, st[t], newcells, removed)
        if removed:
            late_aux.append((arm, st[t], 'removed', removed))
        for c in entering:
            tot[cls[c]] += 1
            per_op[c][cls[c]] += 1
            if cls[c] == 'loop' and any(cls.get(x) == 'fill' for x in faces if x in newcells and c in dict((cc[0], cc[2]) for cc in spec['cells'])[x]):
                fill_same += 1
        narrows += 1
        nmulti += len(entering) > 1
        kersum += ker
        ent = ', '.join(f'{tex[c]} ({cls[c]})' for c in entering)
        fc = ', '.join(x.replace('f_', '') for x in faces if x in newcells) or '--'
        lines.append(f'{arm} & {st[t]} & {ent} & $({b0[0]},{b0[1]})\\to({b1[0]},{b1[1]})$ & {ker} & {fc}\\\\')
open(sys.argv[1], 'w', encoding='utf8').write('\n'.join(lines) + '\n')
print('arrows', narrows, 'with several operations', nmulti, 'H0 kernel rank sum', kersum)
print('classes', dict(tot), 'loop closures whose two-cell enters at the same arrow', fill_same)
print('per op', {o: dict(per_op[o]) for o in ops})
print('arrows with other entering edges', late_aux)
