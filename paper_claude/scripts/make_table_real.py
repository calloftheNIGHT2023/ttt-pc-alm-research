"""Held-out table of paper_claude from raw results: two-seed mean held-out NMSE on the three domains.
NLP/Graph: rebuilt bases, seeds 449003 (r19 + r17_b) and 449004 (r20). CV: PCA-64 code, seeds 449101 (r8, r10, r_cv_pr)
and 449102 (r16_a/b/c). Self-iteration on CV is the member selected on training images (g=1, R=8)."""
import json
from pathlib import Path
import numpy as np

import os
ROOT = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("TTT_RESULTS", ROOT / "results"))
OUT = Path(__file__).resolve().parents[1] / 'tables'; OUT.mkdir(exist_ok=True)
L = lambda r: json.loads((RES / r / 'results.json').read_text())


def attr(run, m, k):
    J = L(run)['results']
    return J[m]['eval_test'][k]['pooled_nmse_mean'] if m in J else None


def cv(run, m, k, ens=False):
    J = L(run)
    if ens:
        return J['ensemble'][m][k]['nmse_mean'] if m in J.get('ensemble', {}) else None
    return J[m]['eval_test_images'][k]['nmse_mean'] if m in J else None


def mean2(a, b):
    return None if a is None or b is None else (a + b) / 2


rows = [('Selected solver', 'select_cv', ('cv_ens', 'pca_pcalm_prox')),
        ('\\quad leaky member (PC-ALM)', 'ttt_pcalm_prox', ('cv_ens', 'pca_pcalm_prox')),
        ('\\quad gradient member (GD-soft)', 'ttt_gd_soft', ('cv_ens', 'pca_gd_soft')),
        ('Full-batch GD', 'ttt_gd_full', ('cv', 'ttt_gd_full')),
        ('Single-pass GD', 'ttt_gd_official', ('cv', 'ttt_gd_official')),
        ('Closed form, quadratic features', 'ttt_quad_ridge', ('cv', 'ttt_quad_ridge')),
        ('Transformer (additional layers)', 'transformer', ('cv', 'transformer'))]
seedA = {'nlp': ('r19_nlp_select_s3', 'r17_nlp_rebuilt_s3_b'), 'graph': ('r19_graph_select_s3', 'r17_graph_rebuilt_s3_b')}
seedB = {'nlp': 'r20_nlp_select_s4', 'graph': 'r20_graph_select_s4'}
cvA = {'pca_pcalm_prox': 'r8_cv_ens', 'pca_gd_soft': 'r8_cv_ens', 'ttt_gd_full': 'r_cv_pr', 'ttt_gd_official': 'r_cv_pr', 'ttt_quad_ridge': 'r10_cv_quad', 'transformer': 'r10_cv_quad'}
cvB = {'pca_pcalm_prox': 'r16_cv_s2_a', 'pca_gd_soft': 'r16_cv_s2_a', 'ttt_gd_full': 'r16_cv_s2_b', 'ttt_gd_official': 'r16_cv_s2_b', 'ttt_quad_ridge': 'r16_cv_s2_c', 'transformer': 'r16_cv_s2_c'}

table = {}
for lab, m, (kind, mcv) in rows:
    vals = []
    for dom in ('nlp', 'graph'):
        for k in ('2.0', '4.0', '8.0'):
            a = attr(seedA[dom][0], m, k)
            if a is None:
                a = attr(seedA[dom][1], m, k)
            vals.append(mean2(a, attr(seedB[dom], m, k)))
    for k in ('2.0', '3.0', '4.0', '6.0'):
        e = kind == 'cv_ens'
        vals.append(mean2(cv(cvA[mcv], mcv, k, e), cv(cvB[mcv], mcv, k, e)))
    table[lab] = vals

cols = len(next(iter(table.values())))
best = [min(v[i] for v in table.values() if v[i] is not None) for i in range(cols)]
fmt = lambda x, i: '--' if x is None else (f'\\textbf{{{x:.3f}}}' if abs(x - best[i]) < 5e-4 else f'{x:.3f}')
lines = ['\\begin{tabular}{l' + 'c' * cols + '}', '\\toprule',
         ' & \\multicolumn{3}{c}{NLP (GloVe)} & \\multicolumn{3}{c}{Graph (GINE)} & \\multicolumn{4}{c}{CV (PCA-64)}\\\\',
         '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-11}',
         'Inner loop & $2d$ & $4d$ & $8d$ & $2d$ & $4d$ & $8d$ & $2m$ & $3m$ & $4m$ & $6m$\\\\', '\\midrule']
for lab, v in table.items():
    lines.append(lab + ' & ' + ' & '.join(fmt(x, i) for i, x in enumerate(v)) + '\\\\')
    if lab.startswith('\\quad gradient'):
        lines.append('\\midrule')
lines += ['\\bottomrule', '\\end{tabular}']
(OUT / 'table_real.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
(OUT / 'table_real.json').write_text(json.dumps(table, indent=1))
print('\n'.join(lines))
