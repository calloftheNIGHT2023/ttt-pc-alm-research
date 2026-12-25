"""Figures for paper_claude, regenerated from raw result JSONs following the scientific-figure-making skill
(house palette, Arial/Helvetica stack, top/right spines off, frameless legends, dedicated legend panels,
tight_layout(pad=2), 300 dpi, PDF + PNG, editable SVG text)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import os
ROOT = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("TTT_RESULTS", ROOT / "results"))
FIG = ROOT / 'figures'
FIG.mkdir(exist_ok=True)

PALETTE = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "green_1": "#DDF3DE", "green_2": "#AADCA9",
           "green_3": "#8BCF8B", "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
           "neutral": "#CFCECE", "highlight": "#FFD700", "teal": "#42949E", "violet": "#9A4D8E",
           "gray_dark": "#4D4D4D", "gray_mid": "#767676"}
plt.rcParams.update({"svg.hashsalt": "geometry-credit", "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 16,
                     "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 2,
                     "legend.frameon": False, "svg.fonttype": "none", "lines.linewidth": 2.5, "lines.markersize": 7,
                     "xtick.major.width": 2, "ytick.major.width": 2, "mathtext.fontset": "dejavusans"})
# semantic roles: blue = self-iteration (proposed), reds/violet/teal = baselines, grays = references
ROLE = {"self": PALETTE["blue_main"], "self2": PALETTE["blue_secondary"], "gd_full": PALETTE["red_strong"],
        "gd_off": PALETTE["red_2"], "quad": PALETTE["teal"], "tf": PALETTE["violet"], "ref": PALETTE["gray_mid"]}


def load(run):
    return json.loads((RES / run / 'results.json').read_text())


def finalize(fig, name, pad=2.0):
    if len(fig.axes) == 6:
        # Keep all legends outside the data panel, including the log-scale sweeps.
        for panel in fig.axes:
            legend = panel.get_legend()
            handles = getattr(legend, "legend_handles", getattr(legend, "legendHandles", []))
            labels = [obj.get_text() for obj in legend.get_texts()]
            ncols = 1 if any(len(t) > 30 for t in labels) else 2
            if len(labels) > 4:
                ncols = 2
            panel.legend(handles, labels, fontsize=12.7, loc="upper center", ncol=ncols,
                         bbox_to_anchor=(.50, -.235), borderaxespad=0, frameon=False,
                         columnspacing=.85, labelspacing=.25, handlelength=1.45, handletextpad=.45)
        fig.subplots_adjust(left=.069, right=.991, bottom=.155, top=.952, wspace=.37, hspace=.82)
    else:
        fig.tight_layout(pad=pad)
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(FIG / f'{name}.{ext}', dpi=300, metadata=({"CreationDate": None} if ext == "pdf" else {"Date": None} if ext == "svg" else {}))
    plt.close(fig)


def legend_panel(ax, handles, labels, ncol=1, fontsize=15):
    ax.set_axis_off(); ax.legend(handles, labels, loc='center', ncol=ncol, fontsize=fontsize, handlelength=2.2)


def attr(run, model, key='4.0'):
    return load(run)['results'][model]['eval_test'][key]['pooled_nmse_mean']


def attr_curve(run, model):
    ev = load(run)['results'][model]['eval_test']
    return [ev[k]['pooled_nmse_mean'] for k in ('2.0', '4.0', '8.0')]


# ============================================================ Figure 1: controlled bases, R1--R4 and R6
Q = load('q1_requirements')
fig, axes = plt.subplots(2, 3, figsize=(19.2, 11.9))
axes = axes.ravel()

ax = axes[0]
for sig, ls in ((0.25, '--'), (0.5, '-')):
    rows = [r for r in Q['r1'] if r['sigma'] == sig]; n = [r['n_over_d'] for r in rows]
    ax.plot(n, [r['hard_alm_v0']['param_err'] for r in rows], ls, marker='o', color=ROLE['gd_full'])
    ax.plot(n, [r['gd_erm']['param_err'] for r in rows], ls, marker='s', color=ROLE['ref'])
    ax.plot(n, [r['em_posterior_oracle_tau']['param_err'] for r in rows], ls, marker='^', color=ROLE['self'])
ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xlabel('context size $n/d$'); ax.set_ylabel('parameter error')
ax.set_title('(a)', loc='left', fontsize=16)
ax.legend([Line2D([], [], color=ROLE['gd_full'], marker='o'), Line2D([], [], color=ROLE['ref'], marker='s'),
           Line2D([], [], color=ROLE['self'], marker='^'), Line2D([], [], color='k', ls='-'), Line2D([], [], color='k', ls='--')],
          ['hard inversion', 'ERM (gradient)', 'posterior inversion', r'solid: $\sigma$=0.5', r'dashed: $\sigma$=0.25'], fontsize=12.5, loc='lower left')

ax = axes[1]
cols = {0.0: PALETTE['blue_main'], 0.1: PALETTE['blue_secondary'], 0.3: PALETTE['red_2'], 0.5: PALETTE['red_strong']}
for sig, col in cols.items():
    rows = [r for r in Q['r2'] if r['sigma'] == sig and r['n_over_d'] == 4]
    xs = [0.01 if r['v'] == 0 else (30.0 if not np.isfinite(r['v']) else r['v']) for r in rows]
    ax.plot(xs, [r['success'] for r in rows], '-o', color=col, label=rf'$\sigma$={sig}')
ax.set_xscale('log'); ax.set_xticks([0.01, 0.1, 1, 10, 30]); ax.set_xticklabels(['0', '0.1', '1', '10', r'$\infty$'])
ax.set_xlabel('multiplier leak $v$'); ax.set_ylabel('success rate ($n=4d$)'); ax.set_ylim(-0.03, 1.03)
ax.set_title('(b)', loc='left', fontsize=16); ax.legend(fontsize=13, loc='lower left')

ax = axes[2]
for sig, ls in ((0.25, '--'), (0.5, '-')):
    rows = [r for r in Q['r3'] if r['sigma'] == sig]; n = [r['n_over_d'] for r in rows]
    ax.plot(n, [r['raw_ratio'] for r in rows], ls, marker='o', color=ROLE['gd_full'])
    ax.plot(n, [r['corrected_ratio'] for r in rows], ls, marker='^', color=ROLE['self'])
rows = [r for r in Q['r3'] if r['sigma'] == 0.5]
ax.plot([r['n_over_d'] for r in rows], [r['theory_raw_ratio'] for r in rows], ':', color='k', lw=2)
ax.axhline(1, color=ROLE['ref'], lw=1.5); ax.set_xscale('log', base=2); ax.set_xlabel('context size $n/d$')
ax.set_ylabel('RSS ratio to oracle residual'); ax.set_title('(c)', loc='left', fontsize=16)
ax.legend([Line2D([], [], color=ROLE['gd_full'], marker='o'), Line2D([], [], color=ROLE['self'], marker='^'), Line2D([], [], color='k', ls=':')],
          ['RSS$/n$', r'RSS$/(n-\mathrm{df})$', r'linear $1-\mathrm{df}/n$'], fontsize=13, loc='lower right')

ax = axes[3]
rows = Q['r4']; n = [r['n_over_d'] for r in rows]
ax.plot(n, [r['single_chain'] for r in rows], '-o', color=ROLE['gd_full'], label='single chain')
ax.plot(n, [r['best_of_R'] for r in rows], '--s', color=PALETTE['green_3'], label='best of 16 (search)')
ax.plot(n, [r['posterior_mixture'] for r in rows], '-^', color=ROLE['self'], label='mixture of 16')
ax.axvline(2 - 1 / 32, color='k', lw=1.5, ls=':')
ax.set_yscale('log'); ax.set_xlabel('context size $n/d$'); ax.set_ylabel('excess query risk')
ax.set_title('(d)', loc='left', fontsize=16); ax.legend(fontsize=12, loc='upper right')

ax = axes[4]                                   # R6: derivative ladder (q3, 4096 tasks, bootstrap 95% CI)
C1 = json.loads((RES / 'q3_chain_closure' / 'results.json').read_text())['c1_derivative_ladder']
hs = ['0.4', '0.2', '0.1', '0.05', '0.025', '0.0125']; hx = [float(h) for h in hs]
for (sig, knob, at, col, lab) in ((0.0, 'log_v', 0.0, ROLE['self'], r'$v$=1, $\sigma$=0'), (0.3, 'log_rho', 0.0, PALETTE['teal'], r'$\rho$=1, $\sigma$=0.3')):
    r = next(r for r in C1 if r['sigma'] == sig and r['knob'] == knob and abs(r['at'] - at) < 1e-9 and r['local'] == 'hard')
    m = [r['finite_difference'][h]['mean'] for h in hs]; lo = [r['finite_difference'][h]['ci95'][0] for h in hs]; hi = [r['finite_difference'][h]['ci95'][1] for h in hs]
    ax.fill_between(hx, lo, hi, color=col, alpha=0.2, lw=0)
    ax.plot(hx, m, '-o', color=col, label=f'FD, {lab}')
    ax.axhline(r['autograd_mean'], color=col, ls='--', lw=2, label=f'BP, {lab}')
ax.axhline(0, color='k', lw=1)
ax.set_xscale('log'); ax.set_xlabel(r'step $h$ in $\log\phi$'); ax.set_ylabel(r'$dL/d\log\phi$ (hard branches)')
ax.set_title('(e)', loc='left', fontsize=16); ax.legend(fontsize=11.5, loc='upper left')
ax = axes[5]
# Exact branch threshold c_t/(1+c_t) for an initial signed fit.
steps = np.arange(0, 9)
for g, color, marker in [(.15, ROLE["ref"], "^"), (.20, ROLE["gd_full"], "s"), (.5, ROLE["self"], "o")]:
    c = g*(1-g**steps)/(1-g)
    ax.plot(steps, c/(1+c), marker=marker, color=color, label=rf"$\gamma={g:g}$")
ax.axhline(.15, color="black", lw=1.5, ls=":", label="example margin")
ax.set_xlabel("iterations at a signed fit")
ax.set_ylabel("switch threshold")
ax.set_title("(f)", loc="left", fontsize=16)
ax.set_ylim(-.015, .54)
ax.legend(loc="center right", fontsize=12, ncol=2)
finalize(fig, 'fig_controlled')

cvj = load('r_cv_pr')
# Held-out results from the original comparison protocol
fig, axes = plt.subplots(1, 4, figsize=(23, 6.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.62]))
TB = json.loads((Path(__file__).resolve().parents[1] / 'tables' / 'table_real.json').read_text())   # two-seed means (make_table_real.py)
series = [('Selected solver', '-D', ROLE['self'], 3.4, 'selected solver'),
          ('\\quad leaky member (PC-ALM)', '--D', ROLE['self2'], 2.2, 'leaky member (PC-ALM)'),
          ('\\quad gradient member (GD-soft)', '--o', PALETTE['green_3'], 2.2, 'gradient member (GD-soft)'),
          ('Full-batch GD', '-o', ROLE['gd_full'], 2.2, 'Full-batch GD'),
          ('Single-pass GD', ':o', ROLE['gd_off'], 2.2, 'Single-pass GD'),
          ('Closed form, quadratic features', '-s', ROLE['quad'], 2.2, 'closed form,\nquadratic features'),
          ('Transformer (additional layers)', '-^', ROLE['tf'], 2.2, 'Transformer')]
slices = {0: (slice(0, 3), [2, 4, 8], ['2d', '4d', '8d'], '(a) GloVe', (0.6, 1.02)),
          1: (slice(3, 6), [2, 4, 8], ['2d', '4d', '8d'], '(b) GINE', (0.55, 2.5)),
          2: (slice(6, 10), [2, 3, 4, 6], ['2m', '3m', '4m', '6m'], '(c) PCA-64', (0.0, 0.55))}
handles = []
for ai, (sl, n, lab, title, yl) in slices.items():
    ax = axes[ai]
    for si, (key, sty, col, lw, _) in enumerate(series):
        y = [v if v is not None else np.nan for v in TB[key][sl]]
        h, = ax.plot(n, y, sty, color=col, lw=lw, ms=8 if lw > 3 else 6)
        if ai == 0:
            handles.append(h)
    if ai < 2:
        ax.set_xscale('log', base=2)
    ax.set_xticks(n); ax.set_xticklabels(lab); ax.set_ylim(*yl)
    ax.set_xlabel('context size $n$' if ai < 2 else 'measurements $n$'); ax.set_ylabel('Query NMSE')
    ax.set_title(title, fontsize=16)
floor = cvj['projected_true_image_floor']['nmse_mean']
hf = axes[2].axhline(floor, color=ROLE['ref'], lw=2, ls=':')
legend_panel(axes[3], handles + [hf], [x[4] for x in series] + ['projected image probe'], fontsize=14)
finalize(fig, 'fig_real')
# ============================================================ Figure 4: mechanism experiments, theory vs measurement
M = json.loads((RES / 'q2_mechanisms' / 'results.json').read_text())
Mb = json.loads((RES / 'q2_mechanisms' / 'results_b.json').read_text())
M4 = json.loads((RES / 'q2_mechanisms' / 'results_b_m4.json').read_text())['m4_fixed_points']
fig, axes = plt.subplots(2, 3, figsize=(19.2, 11.9))
axes = axes.ravel()

ax = axes[0]; rows = M['m1_floor']; nu_ = [r['nu'] for r in rows]
# Use the closed form, retaining the historical Monte Carlo estimates in the JSON.
corr = 1.0 - np.asarray(nu_)
floor = (1 - 2 / np.pi * (np.sqrt(1 - corr**2) + corr*np.arcsin(corr))) / (1 - 2 / np.pi)
ax.fill_between(nu_, 0, floor, color=PALETTE['red_1'], alpha=0.75, lw=0)
ax.plot(nu_, floor, color=PALETTE['red_strong'], lw=3, label=r'theory floor$(\nu)$')
ax.plot(nu_, [r['bayes_oracle'] for r in rows], 'o', color='white', markeredgecolor='black', mew=2, ms=9, label='Bayes oracle')
for key, lab, col, mk in (('oracle_probe_abs', r'oracle $|u^\top k|$', ROLE['ref'], 's'), ('self_iteration', 'self-iteration', ROLE['self'], 'D'),
                          ('quad_closed_form', 'closed form, quadratic', ROLE['quad'], '^'), ('ttt_gd_full', 'Full-batch GD', ROLE['gd_full'], 'v')):
    ax.plot(nu_, [r[key] for r in rows], '-' + mk, color=col, label=lab, ms=7)
ax.set_xlabel(r'base noise ratio $\nu$'); ax.set_ylabel('NMSE ($n=4d$)'); ax.set_ylim(bottom=0)
ax.set_title('(a)', loc='left', fontsize=16); ax.legend(fontsize=11.5, loc='upper left')

ax = axes[1]; rows = M['m2_identifiability']; x = [r['n_over_d'] for r in rows]
import math as _m
c_d = _m.sqrt(2 / 32) * _m.exp(_m.lgamma(33 / 2) - _m.lgamma(16)); kap = (1 - 2 / _m.pi) / (1 - 2 / _m.pi * c_d ** 2)
xs = np.linspace(0.5, 1.0, 20); ax.fill_between(xs, 0, kap * (1 - xs), color=PALETTE['red_1'], alpha=0.75, lw=0)
ax.plot(xs, kap * (1 - xs), color=PALETTE['red_strong'], lw=3, label=r'$\kappa_d(1-n/d)$')
ax.plot(x, [r['bayes_with_signs'] for r in rows], '-o', color=ROLE['ref'], label='Known signs')
ax.plot(x, [min(r['self_iteration'], 3.0) for r in rows], '-D', color=ROLE['self'], label='16 chains')
ax.plot(x, [min(r['ttt_gd_full'], 3.0) for r in rows], '-v', color=ROLE['gd_full'], label='Full-batch GD')
ax.axvline(2 - 1 / 32, color='k', ls=':', lw=1.5)
ax.set_ylim(0, 3.05); ax.set_xlabel('context size $n/d$'); ax.set_ylabel('NMSE (clipped at 3)')
ax.set_title('(b)', loc='left', fontsize=16); ax.legend(fontsize=11.5, loc='upper right', bbox_to_anchor=(1.0, 0.93))

ax = axes[2]; rows = M['m3_bias']; sg = [r['sigma'] for r in rows]
sigma = np.asarray(sg)
ax.plot(sg, 2 / np.pi * (sigma + np.arctan(1/sigma)), color=PALETTE['red_strong'], lw=3, label=r'theory $\alpha^\star=1+c_\sigma$')
ax.errorbar(sg, [r['erm_norm'] for r in rows], yerr=[2 * r['erm_norm_se'] for r in rows], fmt='o', color=ROLE['gd_full'], ms=8, capsize=4, lw=2, label='ERM fit')
ax.plot(sg, [r['posterior_norm'] for r in rows], '-D', color=ROLE['self'], label='posterior inversion')
ax.axhline(1, color=ROLE['ref'], lw=1.5, ls=':')
ax.set_xlabel(r'noise $\sigma$'); ax.set_ylabel(r'$\|\hat w\|/\|w^\star\|$ ($n=64d$)')
ax.set_title('(c)', loc='left', fontsize=16); ax.legend(fontsize=12.5, loc='upper left')

ax = axes[3]; vs = [r['v'] for r in M4]; xpos = np.arange(len(vs))
ax.bar(xpos - 0.2, [max(r['rel_err_converged_max'], 1e-17) for r in M4], 0.4, color=ROLE['self'], edgecolor='black', linewidth=1.5, label=r'Ridge at $\mu_v$')
ax.bar(xpos + 0.2, [r['rel_diff_vs_unleaked_ridge'] for r in M4], 0.4, color=ROLE['gd_full'], edgecolor='black', linewidth=1.5, label=r'Ridge at $\rho\mu/2$')
ax.set_yscale('log'); ax.set_ylim(1e-17, 3); ax.set_xticks(xpos); ax.set_xticklabels([f'{v:g}' for v in vs])
ax.set_xlabel('multiplier leak $v$'); ax.set_ylabel('relative difference')
ax.set_title('(d)', loc='left', fontsize=16); ax.legend(fontsize=11, loc='upper left', frameon=True, facecolor='white', framealpha=.9)

ax = axes[4]
opt = Mb['m5_optimal_features']; rel = M['m5_fixed_features']
lo = [r['lower_bound_theory'] for r in opt]
ax.plot([0, 1], [0, 1], color='k', lw=1.5, ls=':')
ax.scatter([r['lower_bound_theory'] for r in rel if r['features'] == 'random_relu'], [r['measured_nmse'] for r in rel if r['features'] == 'random_relu'],
           s=110, color=ROLE['gd_full'], edgecolor='black', linewidth=1.3, label='random ReLU features')
ax.scatter(lo, [r['measured_nmse'] for r in opt], s=150, marker='D', color=ROLE['self'], edgecolor='black', linewidth=1.3, label='optimal $M=d$ features')
ax.set_xlim(-0.03, 1.02); ax.set_ylim(0, 1.1); ax.set_xlabel('Cubic lower bound'); ax.set_ylabel('measured error (oracle fit)')
ax.set_title('(e)', loc='left', fontsize=16); ax.legend(fontsize=12.5, loc='upper left')
ax = axes[5]
gammas = np.arange(1, 51) / 100
ax.plot(gammas, np.full_like(gammas, 5/16), '--', lw=2.6, color=ROLE['gd_full'], label='sign ridge')
ax.plot(gammas, np.where(gammas <= .20, 5/16, 1/20), 'o', color=ROLE['self'], ms=5, label='PC-ALM')
ax.axhline(4/45, color=ROLE['ref'], ls=':', lw=2.4, label='Fixed ridge bound')
ax.set_ylim(.0, .355)
ax.set_xlabel(r'residual coefficient $\gamma$')
ax.set_ylabel('exact query MSE')
ax.set_title('(f)', loc='left', fontsize=16)
ax.legend(fontsize=12, loc='center right')
finalize(fig, 'fig_mechanisms')
print('written:', sorted(p.name for p in FIG.glob('fig_*')))
