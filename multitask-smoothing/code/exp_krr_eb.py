"""Experiment B, addition: empirical-Bayes fit of the spectral family (EB-Spec).

Regenerates exactly the training and evaluation tasks of exp_krr.py (same seeds and
draw order) and appends EB-Spec rows to expB_krr_raw.csv / expB_krr_summary.csv,
leaving the rows of the other procedures unchanged.

EB-Spec: in each training task, least-squares Fourier coefficients on all n + m rows;
the noise variance is the pooled residual variance, and the variance of each frequency
is the mean square of its coefficients across tasks minus the noise part
(sigma^2 times the diagonal of (Phi'Phi)^{-1}), truncated at zero.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from exp_krr import NS, TS, M, REPS, NEVAL, SEED

OUT = sys.argv[1] if len(sys.argv) > 1 else 'results'


def fit_spectral_eb(x, y, K=KMAX):
    """x, y: T x N (all rows of each task). Returns per-frequency variances and noise variance."""
    m2, dg, rss, dof = [], [], 0.0, 0
    for xt, yt in zip(x, y):
        P = basis(xt, K)
        G = np.linalg.inv(P.T @ P)
        c = G @ P.T @ yt
        r = yt - P @ c
        m2.append(c ** 2); dg.append(np.diag(G))
        rss += r @ r; dof += len(yt) - 2 * K
    s2 = rss / dof
    th = np.mean(m2, 0) - s2 * np.mean(dg, 0)          # per coordinate (cos, sin interleaved)
    th = np.maximum(0.5 * (th[0::2] + th[1::2]), 0.0)  # both members of a pair share a variance
    return th, s2


rows = []
for n in NS:
    rng = np.random.default_rng([SEED, n, 999])
    ev = sample_tasks(rng, NEVAL, n, 1, BAND_Q, 1.0)
    Phi = basis(ev['xc'])
    bo = spectral_post_mean(Phi, ev['yc'], pad(BAND_Q), 1.0)
    orc = np.sum((bo - ev['beta']) ** 2, 1).mean()
    for r in range(REPS):
        rng = np.random.default_rng([SEED, n, r])
        tr = sample_tasks(rng, max(TS), n, M, BAND_Q, 1.0)
        for T in TS:
            xa = np.concatenate([tr['xc'][:T], tr['xq'][:T]], 1)
            ya = np.concatenate([tr['yc'][:T], tr['yq'][:T]], 1)
            th, s2 = fit_spectral_eb(xa, ya)
            bh = spectral_post_mean(Phi, ev['yc'], th, s2)
            rows.append(dict(n=n, rep=r, T=T, method='EB-Spec',
                             risk=np.mean(np.sum((bh - ev['beta']) ** 2, 1)),
                             theta_err=float(np.sum((th - pad(BAND_Q)) ** 2)), s2=s2))
    print('done n', n, 'oracle', round(orc, 4), flush=True)

new = pd.DataFrame(rows)
raw = pd.read_csv(f'{OUT}/expB_krr_raw.csv')
raw = pd.concat([raw[raw.method != 'EB-Spec'], new], ignore_index=True)
raw.to_csv(f'{OUT}/expB_krr_raw.csv', index=False)
orc = raw[raw.method == 'Oracle'].set_index('n').risk
s = raw.groupby(['n', 'T', 'method']).risk.agg(['mean', 'std', 'count']).reset_index()
s['se'] = s['std'] / np.sqrt(s['count'])
s['ratio'] = s['mean'] / s.n.map(orc)
s.to_csv(f'{OUT}/expB_krr_summary.csv', index=False)
pd.set_option('display.width', 200)
print(s[s.method.isin(['EB-Spec', 'MoM-Spec', 'PT-Spec'])].pivot_table(index=['n', 'T'], columns='method', values='ratio').round(4).to_string())
