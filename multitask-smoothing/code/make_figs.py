import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = sys.argv[1] if len(sys.argv) > 1 else 'results'
F = sys.argv[2] if len(sys.argv) > 2 else 'paper'
C = dict(blue='#257de0', orange='#f47230', aqua='#00b894', yellow='#f2a600')
TXT, GRID = '#191919', '#d9d9d9'
plt.rcParams.update({'font.size': 8.5, 'axes.edgecolor': '#666666', 'axes.labelcolor': TXT,
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.spines.top': False,
                     'axes.spines.right': False, 'lines.linewidth': 1.6, 'lines.markersize': 5,
                     'legend.frameon': False, 'font.family': 'serif'})

def grid(ax):
    ax.grid(True, which='major', color=GRID, lw=0.5); ax.set_axisbelow(True)

# ---------------- Figure 1: Experiment A
A = pd.read_csv(f'{R}/expA_sequence.csv')
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
sty = {'M1': (C['blue'], 'o'), 'M1q': (C['aqua'], 's'), 'M2': (C['orange'], '^')}
for ax, n in zip(axs, sorted(A.n.unique())):
    d = A[A.n == n]
    for k, (col, mk) in sty.items():
        e = d[d.method == k]
        ax.plot(e['T'], e.ratio - 1, marker=mk, color=col, label=k, ls='-')
        ax.plot(e['T'], e.c_theory / e['T'] / e.oracle, color=col, ls=':', lw=1)
    m0 = d[d.method == 'M0'].ratio.iloc[0] - 1
    ax.axhline(m0, color='#666666', ls='--', lw=1)
    if n == 32:
        ax.text(1024, m0 * 1.3, 'M0 (context only)', fontsize=7, color='#666666', ha='right')
    ax.set_xscale('log'); ax.set_yscale('log'); grid(ax)
    ax.set_xticks([4, 16, 64, 256, 1024]); ax.set_xticklabels(['4', '16', '64', '256', '1024'])
    ax.minorticks_off()
    ax.set_title(f'$n={n}$', fontsize=9); ax.set_xlabel('tasks $T$')
axs[0].set_ylabel('excess risk / oracle risk')
axs[0].legend(loc='lower left', fontsize=7.5)
axs[3].text(1024, 3e-5, 'dotted: $c(n)/(T R^*)$', fontsize=7, color='#666666', ha='right')
fig.tight_layout(); fig.savefig(f'{F}/fig_taskcount.pdf'); plt.close(fig)

# ---------------- Figure 2: Experiment B
S = pd.read_csv(f'{R}/expB_krr_summary.csv')
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
sty = {'PT-RBF': (C['orange'], '^'), 'PT-Spec': (C['blue'], 'o'), 'MoM-Spec': (C['aqua'], 's'),
       'EB-Spec': (C['yellow'], 'D')}
for ax, n in zip(axs, sorted(S.n.unique())):
    d = S[S.n == n]
    for k, (col, mk) in sty.items():
        e = d[d.method == k]
        ax.errorbar(e['T'], e.ratio, yerr=2 * e.se / d[d.method == 'Oracle']['mean'].iloc[0],
                    marker=mk, color=col, label=k, capsize=2, lw=1.6)
    co = d[d.method == 'CO-RBF'].ratio.iloc[0]; rb = d[d.method == 'RBF-best'].ratio.iloc[0]
    ax.axhline(co, color='#666666', ls='--', lw=1)
    ax.text(300, co + 0.06, 'context-only RBF', fontsize=7, color='#666666', ha='right', va='bottom')
    ax.axhline(rb, color=C['orange'], ls=':', lw=1)
    ax.text(300, rb - 0.06, 'best fixed RBF', fontsize=7, color=TXT, ha='right', va='top')
    ax.axhline(1, color=TXT, lw=0.6)
    ax.set_xscale('log'); grid(ax); ax.set_ylim(0.85, 4.1)
    ax.set_xticks([4, 16, 64, 256]); ax.set_xticklabels(['4', '16', '64', '256']); ax.minorticks_off()
    ax.set_title(f'$n={n}$', fontsize=9); ax.set_xlabel('tasks $T$')
axs[0].set_ylabel('integrated risk / oracle')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f'{F}/fig_krr.pdf'); plt.close(fig)

# ---------------- Figure 3: filter acceptance
D = pd.read_csv(f'{R}/expC_filter_diag.csv')
edges = np.linspace(-1, np.log10(50), 13)
D['bin'] = pd.cut(np.log10(D.s2), edges, include_lowest=True)
g = D.groupby('bin', observed=True).dropped.agg(['mean', 'count'])
mid = 10 ** ((edges[:-1] + edges[1:]) / 2)
se = np.sqrt(g['mean'] * (1 - g['mean']) / g['count'])
fig, ax = plt.subplots(figsize=(3.4, 2.2))
ax.errorbar(mid, g['mean'], yerr=2 * se, marker='o', color=C['blue'], capsize=2)
ax.set_xscale('log'); grid(ax)
ax.set_xlabel(r'task noise variance $\sigma_t^2$ (signal variance 5.32)')
ax.set_ylabel('probability dropped\n(one checked attempt)')
fig.tight_layout(); fig.savefig(f'{F}/fig_filter.pdf'); plt.close(fig)
print('ok')
