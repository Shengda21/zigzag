"""Pythia-1.4B quantities of Supplement S4.3 with median-over-paraphrase scores (55 checkpoints).

1. cells that leave K_t(0.6) after entering it, with the checkpoints and the score range from entry to the last
   absence;
2. changes of K_t(0.6) between consecutive checkpoints from step 79000 on;
3. the cells behind each degree-zero bar that only the union zigzag has (needs the output of pythia_h0_bars.py);
4. presence of the date cells at theta = 0.7, ..., 0.9;
5. every degree-one bar of the union zigzag at theta = 0.6, ..., 0.9, the cells in which the two checkpoints of its
   bridge differ, and, for transition classes, the bootstrap support of a transition class at the same bridge and
   within one checkpoint (B = 1000, seed 20260925 as in paper_sec4/pythia_h0_bars.py).

Usage, from the repository root:  python followup/median_scores/pythia_details.py [H0_JSON] [B] [SEED]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import median_models  # noqa: E402

ZR = median_models.patch()
REPO = str(median_models.REPO)
import zz_analyze as ZA  # noqa: E402
import cw_zigzag as CW  # noqa: E402

H0 = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'outputs', 'pythia_h0_bars_55.json')
B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 20260925

spec = json.load(open(os.path.join(REPO, 'public_ckpt', 'spec', 'COMPLEX.json'), encoding='utf8'))
cells = ([(v, 0, []) for v in spec['vertices']] + [(e['name'], 1, [e['src'], e['dst']]) for e in spec['edges']]
         + [(f['name'], 2, list(f['cycle'])) for f in spec['faces']])
cx = CW.CWComplex(cells)
names = list(cx.names)
sm = ZR.PublicScoreModel(cells, ZA.load_run(os.path.join(REPO, 'cloud_return_round5', 'public_ckpt', 'runs_merged', 'pythia-1.4b')))
steps = sm.steps
T = len(steps)
S = sm.scores(sm.weights(B, SEED))
arr = np.stack([S[n] for n in names], axis=1)  # [B+1, cells, checkpoints]
pt = arr[0]
mk = ZR.Masker(cx)


def present(masks, i, t):
    return bool(masks[t] >> i & 1)


print('1. cells that leave K_t(0.6) after entering it')
m6 = mk.masks(pt, 0.6)
for i, n in enumerate(names):
    p = [present(m6, i, t) for t in range(T)]
    if any(p):
        first = p.index(True)
        if not all(p[first:]):
            last_off = max(t for t in range(first, T) if not p[t])
            window = pt[i, first:last_off + 1]
            print(f'   {n}: enters at {steps[first]}, last absent at {steps[last_off]}, '
                  f'score between {window.min():.3f} and {window.max():.3f} from entry to last absence')

print('2. changes of K_t(0.6) from step 79000 on:',
      [steps[t + 1] for t in range(T - 1) if steps[t] >= 79000 and m6[t] != m6[t + 1]] or 'none')

print('3. degree-zero bars at theta = 0.6 found only by the union zigzag')
if os.path.exists(H0):
    h0 = json.load(open(H0, encoding='utf8'))
    assert h0['steps'] == steps
    for d in h0['zigzag']:
        if d['finite'] and not d['in_mono']:
            j = d['start_node'] // 2
            cur = set(cx.cells_in(m6[j]))
            before, after = set(cx.cells_in(m6[j - 1])) - cur, set(cx.cells_in(m6[j + 1])) - cur
            print(f"   {d['start']} -> {d['end']}, support {d['support']}: absent at {steps[j]} but present before "
                  f"{sorted(before)} and after {sorted(after)}")
else:
    print('   run pythia_h0_bars.py first')

date_cells = ['e_iso_us', 'e_iso_text', 'e_us_text', 'face_iso_us_text']
print('4. presence of the date cells (1 = in K_t(theta)), checkpoints in order')
for th in (0.7, 0.75, 0.8, 0.85, 0.9):
    ms = mk.masks(pt, th)
    print(f'   theta {th}')
    for c in date_cells:
        i = names.index(c)
        print(f'     {c:18s} ' + ''.join('1' if present(ms, i, t) else '.' for t in range(T)))

print('5. degree-one bars of the union zigzag')
for th in (0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9):
    ms = mk.masks(pt, th)
    bars = ZR.fast_barcode(cx, ms, 1, 'union')
    if not bars:
        print(f'   theta {th}: none')
        continue
    reps = None
    for b in bars:
        j = b[0] // 2
        on_bridge = b[0] % 2 == 1
        transition = b[0] == b[1] and on_bridge
        left, right = set(cx.cells_in(ms[j])), set(cx.cells_in(ms[min(j + 1, T - 1)]))
        where = f'bridge {steps[j]}/{steps[j + 1]}' if on_bridge else f'checkpoint {steps[j]}'
        end = b[1] // 2
        line = (f'   theta {th}: bar {b} born at {where}, last node at '
                + (f'bridge {steps[end]}/{steps[end + 1]}' if b[1] % 2 else f'checkpoint {steps[end]}'))
        if on_bridge:
            line += f'; only at {steps[j]}: {sorted(left - right)}; only at {steps[j + 1]}: {sorted(right - left)}'
        if transition:
            if reps is None:
                reps = []
                for r in range(1, B + 1):
                    rb = ZR.fast_barcode(cx, mk.masks(arr[r], th), 1, 'union')
                    reps.append({x[0] for x in rb if x[0] == x[1] and x[0] % 2 == 1})
            same = sum(b[0] in nodes for nodes in reps) / B
            near = sum(any(abs(b[0] - k) <= 2 for k in nodes) for nodes in reps) / B
            line += f'; transition class, support {same:.3f} at the same bridge, {near:.3f} within one checkpoint'
        print(line, flush=True)
