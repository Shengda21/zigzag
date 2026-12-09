"""Pooled versus median-over-paraphrase results for grokking and Pythia, on the quantities the manuscript reports.

Pooled references are the files already in the repository: the archived grokking analyses
(cloud_return_round4/analysis_r4/grokking_confirm_posthoc, with the legacy temporal statistic, so only the p-value
of the temporal test is compared there), the corrected 55-checkpoint Pythia analysis
(followup/global_endpoint_audit), the archived 33-checkpoint Pythia analysis and paper_sec4/pythia_h0_bars_55.json.

Usage, from the repository root:  python followup/median_scores/compare_results.py
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, 'outputs')


def load(*p):
    return json.load(open(os.path.join(*p), encoding='utf8'))


def show(label, a, b):
    print(f'  {label}: pooled {a} | median {b}' + ('' if a == b else '   <-- differs'))


print('== grokking, ten arms')
differ = set()
for f in sorted(glob.glob(os.path.join(REPO, 'cloud_return_round4/analysis_r4/grokking_confirm_posthoc/MODP_*.robust.json'))):
    name = os.path.basename(f)
    a, b = load(f), load(OUT, 'grokking_confirm_posthoc', name)
    for k in ('point', 'support', 'robust', 'all_robust', 'detail'):
        if a.get(k) != b.get(k):
            differ.add(k)
    show(name[:-12] + ' all criteria robust', a['all_robust'], b['all_robust'])
    show(name[:-12] + ' temporal p', round(a['temporal_S3']['p_lower'], 4), round(b['temporal_S3']['p_lower'], 4))
print('  fields point, support, robust, all_robust, detail that differ in some arm:', sorted(differ) or 'none')

print('== Pythia, 55 checkpoints')
a = load(REPO, 'followup/global_endpoint_audit/pythia-1.4b.corrected.robust.json')
b = load(OUT, 'pythia_runs_55', 'pythia-1.4b.robust.json')
show('point-estimate exits', a['P1']['point_exits'], b['P1']['point_exits'])
show('robust exits', len(a['P1']['robust_exits']), len(b['P1']['robust_exits']))
show('preregistered hypothesis H_P1', a['P1']['H_P1'], b['P1']['H_P1'])
show('decreases of beta_1', [(d['category'], d['theta'], d['to_step'], d['support']) for d in a['P4']['h1_decrease']],
     [(d['category'], d['theta'], d['to_step'], d['support']) for d in b['P4']['h1_decrease']])
show('component merges at theta 0.6 with support >= 0.95',
     [(d['to_step'], d['added'], d['support']) for d in a['P4']['h0_merge'] if d['theta'] == 0.6 and d['support'] >= 0.95],
     [(d['to_step'], d['added'], d['support']) for d in b['P4']['h0_merge'] if d['theta'] == 0.6 and d['support'] >= 0.95])
show('temporal test (observed, null median, p)',
     tuple(round(a['temporal_S3'][k], 4) for k in ('E_obs', 'null_median', 'p_lower')) if 'E_obs' in a['temporal_S3'] else a['temporal_S3'],
     tuple(round(b['temporal_S3'][k], 4) for k in ('E_obs', 'null_median', 'p_lower')) if 'E_obs' in b['temporal_S3'] else b['temporal_S3'])
ha, hb = load(REPO, 'paper_sec4/pythia_h0_bars_55.json'), load(OUT, 'pythia_h0_bars_55.json')
show('degree-zero bars at theta 0.6', ha['counts'], hb['counts'])
show('supports of the bars found only by the zigzag',
     [d['support'] for d in ha['zigzag'] if d['finite'] and not d['in_mono']],
     [d['support'] for d in hb['zigzag'] if d['finite'] and not d['in_mono']])

print('== Pythia, first 33 checkpoints')
a = load(REPO, 'cloud_return_round4/analysis_r4/pythia_runs/pythia-1.4b.robust.json')
b = load(OUT, 'pythia_runs_33', 'pythia-1.4b.robust.json')
show('point-estimate exits', a['P1']['point_exits'], b['P1']['point_exits'])
show('robust exits', len(a['P1']['robust_exits']), len(b['P1']['robust_exits']))
