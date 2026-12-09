"""Section 5: one set of weights across a tenfold range of length scales.

Writes results/adaptive.json and paper/fig_adaptive.pdf (Tables 4-5, Figure 2).
"""
import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (PAL, FUNS, EVAL_SEED, ell_fixed, ell_loguniform, sample_tasks, pretrain, task_error,
                    vario_h, bias_var, eval_design, closed_form_h, mismatch_ratio, apply)

out_dir, fig_dir = sys.argv[1], sys.argv[2]
LO, HI = 0.03, 0.3
th_fix = pretrain('fixed', ell_loguniform(LO, HI), 1000)
th_ad = pretrain('vario', ell_loguniform(LO, HI), 2000)
h_fix = math.exp(th_fix[0])
kappa_Q = 3 / (4 * math.log(HI / LO)) * (LO ** -4 - HI ** -4)   # E[3/l^4], l log-uniform
res = dict(h_fixed=h_fix, h_closed_prior=closed_form_h(kappa_Q), theta=th_ad.tolist(), rows=[])

hgrid = torch.logspace(math.log10(0.004), math.log10(0.12), 80)
ells = np.exp(np.linspace(math.log(LO), math.log(HI), 7))
for i, ell in enumerate(ells):
    T = sample_tasks(1000, ell_fixed(ell), torch.Generator().manual_seed(EVAL_SEED + 100 + i))
    curve = torch.stack([task_error('fixed', torch.tensor([math.log(h)]), T).mean() for h in hgrid])
    j = int(curve.argmin())
    r_fix = task_error('fixed', th_fix, T).mean().item() / curve[j].item()
    r_ad = task_error('vario', th_ad, T).mean().item() / curve[j].item()
    h_ad = vario_h(th_ad, T['xc'], T['yc']).median().item()
    q10, q90 = np.quantile(vario_h(th_ad, T['xc'], T['yc']).numpy(), [0.1, 0.9])
    res['rows'].append(dict(ell=ell, h_oracle=hgrid[j].item(), h_closed=closed_form_h(3 / ell ** 4), h_adapt=h_ad,
                            h_adapt_q10=q10, h_adapt_q90=q90, risk_oracle=curve[j].item(), fixed=r_fix,
                            fixed_pred=mismatch_ratio(h_fix / hgrid[j].item()), adapt=r_ad))

res['funs'] = {}
for fname in ['sine', 'step', 'Doppler']:
    b2, v, r, _ = bias_var('fixed', th_fix, FUNS[fname])
    a2, av, ar, _ = bias_var('vario', th_ad, FUNS[fname])
    from common import noise_draws, N
    X = eval_design(); Y = FUNS[fname](X)[None] + noise_draws(200)
    hm = vario_h(th_ad, X.expand(200, N), Y).mean().item()
    res['funs'][fname] = dict(fixed=dict(h=h_fix, bias2=b2, var=v, risk=r), adapt=dict(h=hm, bias2=a2, var=av, risk=ar))
json.dump(res, open(f'{out_dir}/adaptive.json', 'w'), indent=1)

R = res['rows']
L = [r['ell'] for r in R]
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 3, figsize=(10, 3.1))
ax[0].fill_between(L, [r['h_adapt_q10'] for r in R], [r['h_adapt_q90'] for r in R], color=PAL['green'], alpha=0.2, lw=0)
ax[0].plot(L, [r['h_oracle'] for r in R], 'o', color=PAL['ink'], ms=5, label='oracle (grid search)')
ax[0].plot(L, [r['h_closed'] for r in R], ':', color=PAL['ink'], label='closed form (5)')
ax[0].axhline(h_fix, color=PAL['blue'], ls='--', label=f'fixed head, $h={h_fix:.4f}$')
ax[0].plot(L, [r['h_adapt'] for r in R], 's-', color=PAL['green'], ms=5, label='adaptive head (median, 10-90%)')
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel(r'length scale $\ell$'); ax[0].set_ylabel('bandwidth $h$')
ax[0].legend(frameon=False, fontsize=6.5, loc='upper left'); ax[0].set_title('(a) Bandwidth used and needed')
for a in ax:
    a.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[0].set_xticks([0.03, 0.05, 0.1, 0.2, 0.3]); ax[1].set_xticks([0.03, 0.05, 0.1, 0.2, 0.3]); ax[2].set_xticks([0.3, 0.5, 1, 2])
ax[0].set_yticks([0.01, 0.02, 0.03, 0.05]); ax[0].yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[1].plot(L, [r['fixed'] for r in R], 'o--', color=PAL['blue'], ms=5, label='fixed head')
ax[1].plot(L, [r['adapt'] for r in R], 's-', color=PAL['green'], ms=5, label='adaptive head')
ax[1].set_xscale('log'); ax[1].set_xlabel(r'length scale $\ell$'); ax[1].set_ylabel('risk / oracle risk')
ax[1].legend(frameon=False); ax[1].set_title('(b) Risk relative to the oracle')
rr = np.linspace(0.25, 2.2, 200)
ax[2].plot(rr, mismatch_ratio(rr), color=PAL['ink'], lw=1.5, label=r'$(r^4+4/r)/5$')
ax[2].plot([h_fix / r['h_oracle'] for r in R], [r['fixed'] for r in R], 'o', color=PAL['blue'], ms=5, label='fixed head, measured')
ax[2].set_xscale('log'); ax[2].set_ylim(0.9, 4); ax[2].axvline(1, color=PAL['gray'], lw=0.8, ls=':')
ax[2].set_xlabel(r'$r=h_{\rm fixed}/h_{\rm oracle}$'); ax[2].set_ylabel('risk / oracle risk')
ax[2].legend(frameon=False); ax[2].set_title('(c) Cost of the fixed bandwidth')
ax[1].set_xticks([0.03, 0.05, 0.1, 0.2, 0.3]); ax[1].xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g')); ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
fig.tight_layout()
fig.savefig(f'{fig_dir}/fig_adaptive.pdf')
print(json.dumps(res, indent=1))
