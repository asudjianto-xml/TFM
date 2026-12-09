"""Sections 2-4: one head, the bandwidth it learns, transfer, and dot-product attention.

Writes results/single.json and paper/fig_single.pdf (Tables 1-3, Figure 1).
"""
import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import torch

from common import (PAL, FUNS, GRID, N, SIG, EVAL_SEED, ell_fixed, sample_tasks, pretrain, task_error, nw,
                    bias_var, eval_design, closed_form_h, roughness, mismatch_ratio, apply)

out_dir, fig_dir = sys.argv[1], sys.argv[2]
PRIORS = {'smooth': 0.25, 'rough': 0.04}
res = {}

heads = {}
for k, ell in PRIORS.items():
    heads[k] = pretrain('fixed', ell_fixed(ell), 800)
    h = math.exp(heads[k][0])
    X = eval_design()
    _, A = nw(X[None], X[None], X[None], h, return_weights=True)
    res[k] = dict(ell=ell, h=h, h_closed=closed_form_h(3 / ell ** 4), dof=torch.diagonal(A[0]).sum().item(),
                  dof_approx=1 / (h * math.sqrt(2 * math.pi)))

# task-averaged risk curves and evaluation tasks
hgrid = torch.logspace(math.log10(0.004), math.log10(0.3), 50)
curves, evals = {}, {}
for k, ell in PRIORS.items():
    evals[k] = sample_tasks(1000, ell_fixed(ell), torch.Generator().manual_seed(EVAL_SEED), nq=64)
    curves[k] = [task_error('fixed', torch.tensor([math.log(h)]), evals[k]).mean().item() for h in hgrid]
    res[k]['h_grid_best'] = hgrid[int(torch.tensor(curves[k]).argmin())].item()

# transfer to new functions (Table 2)
fits = {}
for k in PRIORS:
    for fname in ['sine', 'step', 'Doppler']:
        b2, v, r, P = bias_var('fixed', heads[k], FUNS[fname])
        res[k][fname] = dict(bias2=b2, var=v, risk=r)
        fits[(k, fname)] = P.mean(0)
kap = roughness(FUNS['sine'])
h_sine = closed_form_h(kap)
res['sine_opt_h'] = h_sine
res['sine_pred_ratio'] = mismatch_ratio(res['rough']['h'] / h_sine)
res['sine_meas_ratio'] = res['rough']['sine']['risk'] / res['smooth']['sine']['risk']

# where: attention weights equal label derivatives
X = eval_design()
y = FUNS['sine'](X) + SIG * torch.randn(N, generator=torch.Generator().manual_seed(EVAL_SEED + 7))
y.requires_grad_(True)
pred, A = nw(X[None], y[None], torch.tensor([[0.5]]), math.exp(heads['smooth'][0]), return_weights=True)
grad, = torch.autograd.grad(pred.sum(), y)
res['where_maxdiff'] = (grad - A[0, 0]).abs().max().item()
where = (X.numpy(), grad.numpy(), A[0, 0].detach().numpy())

# dot-product attention (Table 3)
dot = {}
for k, ell in PRIORS.items():
    th_dot = pretrain('dot', ell_fixed(ell), 1500)
    th_raw = pretrain('raw', ell_fixed(ell), 1500)
    om, c = math.exp(th_dot[0]), math.exp(th_dot[1])
    dot[k] = dict(omega=om, kappa=c ** 2, h=1 / (om * c), period=2 * math.pi / om,
                  far_weight_log=(c ** 2) * (math.cos(om * 1.0) - 1),
                  raw_a=th_raw[0].item(), raw_b=th_raw[1].item(),
                  mse_distance=task_error('fixed', heads[k], evals[k]).mean().item(),
                  mse_dot=task_error('dot', th_dot, evals[k]).mean().item(),
                  mse_raw=task_error('raw', th_raw, evals[k]).mean().item())
res['dot'] = dot
json.dump(res, open(f'{out_dir}/single.json', 'w'), indent=1)

# Figure 1
col = {'smooth': PAL['blue'], 'rough': PAL['orange']}
lab = {'smooth': r'smooth prior ($\ell=0.25$)', 'rough': r'rough prior ($\ell=0.04$)'}
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(2, 3, figsize=(10, 5.6))
xs, gr, at = where
ax[0, 0].vlines(xs, 0, at, color=PAL['blue'], lw=2, label=r'attention $\alpha_i$')
ax[0, 0].plot(xs, gr, 'x', color=PAL['ink'], ms=5, label=r'$\partial\hat y/\partial y_i$')
ax[0, 0].set_xlim(0.3, 0.7); ax[0, 0].set_xlabel('context input $x_i$'); ax[0, 0].legend(frameon=False, loc='upper left')
ax[0, 0].set_title('(a) Weights and label derivatives, $x=0.5$')
for k in PRIORS:
    ax[0, 1].plot(hgrid, curves[k], color=col[k], lw=2, label=lab[k])
    ax[0, 1].axvline(res[k]['h'], color=col[k], ls='--', lw=1)
    ax[0, 1].axvline(res[k]['h_closed'], color=col[k], ls=':', lw=1)
ax[0, 1].set_xscale('log'); ax[0, 1].set_ylim(0, 0.6); ax[0, 1].set_xlabel('bandwidth $h$')
ax[0, 1].set_ylabel('task-averaged error'); ax[0, 1].legend(frameon=False)
ax[0, 1].set_title('(b) Risk against bandwidth\n(dashed: learned; dotted: closed form)')
u = torch.linspace(-0.25, 0.25, 801)
for k in PRIORS:
    h = res[k]['h']
    ax[0, 2].plot(u, torch.exp(-u ** 2 / (2 * h ** 2)), color=col[k], lw=2, label=f'{k}, $h={h:.3f}$')
ax[0, 2].set_xlabel('$x-x_i$'); ax[0, 2].legend(frameon=False, loc='upper left', fontsize=6.5); ax[0, 2].set_title('(c) Learned kernels')
for j, fname in enumerate(['sine', 'step', 'Doppler']):
    a = ax[1, j]
    a.plot(GRID, FUNS[fname](GRID), color=PAL['ink'], lw=1, label='truth')
    for k in PRIORS:
        a.plot(GRID, fits[(k, fname)], color=col[k], lw=1.5, label=f'{k}-trained head')
    a.set_xlabel('$x$')
    if j == 0:
        handles, labels = a.get_legend_handles_labels()
    a.set_title(f'({"def"[j]}) {fname}: mean fit, 200 noise draws')
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False)
fig.savefig(f'{fig_dir}/fig_single.pdf')
print(json.dumps(res, indent=1))
