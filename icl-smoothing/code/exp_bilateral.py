"""Section 6: response-dependent weights from a second layer.

Pretrains the fixed, variogram and two-layer heads on priors A and B, checks the label-derivative
formula, sweeps tau, runs a grid search and the smoothed-key variant.  All task-averaged errors
for prior B use one evaluation set of 1,000 tasks, so the grid search and the trained heads are
directly comparable.  Writes results/bilateral.json, paper/fig_bilateral.pdf and paper/fig_tau.pdf.
"""
import itertools
import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (PAL, FUNS, GRID, N, SIG, EVAL_SEED, ell_loguniform, sample_tasks, pretrain, task_error,
                    bilateral, nw, bias_var, dof, neg_share, eval_design, noise_draws, jac)

out_dir, fig_dir = sys.argv[1], sys.argv[2]
prior = ell_loguniform(0.03, 0.3)
PJ = {'A': 0.0, 'B': 0.5}
STEPS = {'fixed': 1000, 'vario': 2000, 'bilateral': 2000}
res = {}

TH = {(p, h): pretrain(h, prior, s, p_jump=PJ[p]) for p in PJ for h, s in STEPS.items()}
res['params'] = {f'{p}/{h}': torch.exp(t).tolist() if h != 'vario' else t.tolist() for (p, h), t in TH.items()}

EV = sample_tasks(1000, prior, torch.Generator().manual_seed(EVAL_SEED), p_jump=0.5)
EVJ = sample_tasks(1000, prior, torch.Generator().manual_seed(EVAL_SEED + 1), p_jump=1.0)
res['taskerr_B'] = {h: task_error(h, TH[('B', h)], EV).mean().item() for h in STEPS}
res['taskerr_B_alljumps'] = {h: task_error(h, TH[('B', h)], EVJ).mean().item() for h in STEPS}

# Table 6 and Figure 3c
FN = ['sine', 'step', 'Doppler', 'constant']
tab = {}
for p in PJ:
    for h in STEPS:
        for f in FN:
            b2, v, r, P = bias_var(h, TH[(p, h)], FUNS[f])
            tab[f'{p}/{h}/{f}'] = dict(bias2=b2, var=v, risk=r, dof=dof(h, TH[(p, h)], FUNS[f]))
            if p == 'B' and f == 'step':
                tab[f'{p}/{h}/{f}']['meanfit'] = P.mean(0).tolist()
res['table'] = tab
res['negshare_B'] = {h: max(neg_share(h, TH[('B', h)], FUNS[f]) for f in FN) for h in STEPS}

# mechanism: equation (9) against automatic differentiation, step, query 0.49
h1, h, tau = torch.exp(TH[('B', 'bilateral')])
X = eval_design()
y = FUNS['step'](X) + noise_draws(1)[0]
J = jac('bilateral', TH[('B', 'bilateral')], X, y, torch.tensor([0.49]))[0]
with torch.no_grad():
    yh, A, m = bilateral(X[None], y[None], torch.tensor([[0.49]]), h1, h, tau, return_parts=True)
    a, yh, m = A[0, 0], yh[0, 0], m[0, 0]
    _, B = nw(X[None], y[None], torch.tensor([[0.49]]), h1, return_weights=True)
    beta = B[0, 0]
    V = (a * (y - yh) ** 2).sum()
    J9 = a + (a * (y - yh) * (m - y) + beta * V) / tau ** 2
j_across = int(torch.nonzero(X > 0.5)[0])
res['mechanism'] = dict(max_formula_vs_autograd=(J - J9).abs().max().item(), max_attn_vs_deriv=(J - a).abs().max().item(),
                        sum_deriv=J.sum().item(), x_across=X[j_across].item(),
                        attn_across=a[j_across].item(), deriv_across=J[j_across].item())
mech = (X.numpy(), a.numpy(), J.numpy())

# tau sweep with the two bandwidths fixed (Figure 4)
taus = np.exp(np.linspace(math.log(0.15), math.log(6), 21))
sweep = {f: dict(neg=[], risk=[], dof=[]) for f in FN}
for t in taus:
    th = torch.tensor([math.log(h1), math.log(h), math.log(t)])
    for f in FN:
        sweep[f]['neg'].append(neg_share('bilateral', th, FUNS[f]))
        sweep[f]['risk'].append(bias_var('bilateral', th, FUNS[f])[2])
        sweep[f]['dof'].append(dof('bilateral', th, FUNS[f]))
res['sweep'] = dict(tau=taus.tolist(), **sweep)

# grid search over (h1, h, tau) on the same evaluation tasks; tau = inf is the fixed head
H1 = [0.002, 0.003, 0.004, 0.006, 0.01]
HH = [0.012, 0.014, 0.016, 0.017, 0.018, 0.019, 0.021, 0.024]
TT = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 1e6]
grid = []
for a1, ah, at in itertools.product(H1, HH, TT):
    th = torch.tensor([math.log(a1), math.log(ah), math.log(at)])
    grid.append(dict(h1=a1, h=ah, tau=at, err=task_error('bilateral', th, EV).mean().item(),
                     err_alljumps=task_error('bilateral', th, EVJ).mean().item()))
best = min(grid, key=lambda r: r['err'])
best_inf = min((r for r in grid if r['tau'] == 1e6), key=lambda r: r['err'])
best_j = min(grid, key=lambda r: r['err_alljumps'])
best_j_inf = min((r for r in grid if r['tau'] == 1e6), key=lambda r: r['err_alljumps'])
res['grid'] = dict(best=best, best_no_response=best_inf, best_alljumps=best_j, best_alljumps_no_response=best_j_inf)

# smoothed keys
th_s = pretrain('bilateral-smooth', prior, 2000, p_jump=0.5)
res['smoothed_keys'] = dict(params=torch.exp(th_s).tolist(), err=task_error('bilateral-smooth', th_s, EV).mean().item())
json.dump(res, open(f'{out_dir}/bilateral.json', 'w'), indent=1)

# Figure 3
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
HC = {'fixed': PAL['blue'], 'vario': PAL['green'], 'bilateral': PAL['orange']}
HL = {'fixed': 'fixed', 'vario': 'variogram', 'bilateral': 'two-layer'}
fig, ax = plt.subplots(1, 3, figsize=(10, 3.1))
ax[0].plot(GRID, FUNS['step'](GRID), color=PAL['ink'], lw=1, label='truth')
for hn in STEPS:
    ax[0].plot(GRID, tab[f'B/{hn}/step']['meanfit'], color=HC[hn], lw=1.5,
               label=f"{HL[hn]}, risk {tab[f'B/{hn}/step']['risk']:.3f}")
ax[0].set_xlim(0.3, 0.7); ax[0].set_xlabel('$x$'); ax[0].legend(frameon=False, loc='upper left', fontsize=6.5); ax[0].set_title('(a) Step: mean fits, prior B')
xs, at, jd = mech
sel = (xs > 0.35) & (xs < 0.65)
ax[1].vlines(xs[sel], 0, at[sel], color=PAL['orange'], lw=3, alpha=0.6, label=r'attention $\alpha_j$')
ax[1].plot(xs[sel], jd[sel], 'x', color=PAL['ink'], ms=5, label=r'$\partial\hat y/\partial y_j$')
ax[1].axvline(0.5, color=PAL['gray'], ls=':', lw=0.8)
ax[1].set_xlabel('context input $x_j$'); ax[1].legend(frameon=False); ax[1].set_title('(b) Two-layer head at $x=0.49$')
w = 0.13
for i, (p, hn) in enumerate(itertools.product('AB', STEPS)):
    ax[2].bar(np.arange(4) + (i - 2.5) * w, [tab[f'{p}/{hn}/{f}']['dof'] for f in FN], w * 0.9, color=HC[hn],
              hatch='////' if p == 'B' else None, edgecolor='white', lw=0, label=f'{HL[hn]}, prior {p}')
ax[2].set_xticks(range(4)); ax[2].set_xticklabels(FN); ax[2].set_ylabel('degrees of freedom')
ax[2].set_ylim(0, 1.45 * max(v['dof'] for v in tab.values())); ax[2].legend(frameon=False, ncol=2, fontsize=6.5, loc='upper left'); ax[2].set_title('(c) Degrees of freedom')
fig.tight_layout(); fig.savefig(f'{fig_dir}/fig_bilateral.pdf')

FC = {'sine': PAL['blue'], 'step': PAL['orange'], 'Doppler': PAL['green'], 'constant': PAL['gray']}
fig, ax = plt.subplots(1, 3, figsize=(10, 3.1))
for k, (key, yl, tt) in enumerate([('neg', 'negative share of $|\\partial\\hat y/\\partial y|$ (%)', '(a) Negative derivative weight'),
                                   ('risk', 'integrated risk', '(b) Risk'), ('dof', 'degrees of freedom', '(c) Degrees of freedom')]):
    for f in FN:
        v = np.array(sweep[f][key]) * (100 if key == 'neg' else 1)
        ax[k].plot(taus, v, 'o-', ms=2.5, lw=1.5, color=FC[f], label=f)
    ax[k].axvline(SIG, color=PAL['gray'], ls=':', lw=0.8); ax[k].axvline(tau.item(), color=PAL['ink'], ls='--', lw=0.8)
    ax[k].set_xscale('log'); ax[k].set_xticks([0.2, 0.5, 1, 2, 5]); ax[k].xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax[k].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax[k].set_xlabel(r'$\tau$ (dotted: noise SD; dashed: pretrained)'); ax[k].set_ylabel(yl); ax[k].set_title(tt)
    if key == 'risk':
        ax[k].set_yscale('log'); ax[k].set_yticks([0.02, 0.05, 0.1, 0.2]); ax[k].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g')); ax[k].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[0].legend(frameon=False, loc='upper right')
fig.tight_layout(); fig.savefig(f'{fig_dir}/fig_tau.pdf')
print(json.dumps({k: v for k, v in res.items() if k not in ('sweep', 'table')}, indent=1))
