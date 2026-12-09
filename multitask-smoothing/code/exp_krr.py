"""Experiment B: random-design KRR. Context-only tuning versus predictive and
covariance-moment pretraining of a Gaussian-RBF family and a spectral family."""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, pandas as pd, torch
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from common import *

torch.set_num_threads(1)
OUT = sys.argv[1] if len(sys.argv) > 1 else 'results'
NS = [20, 50, 200]; TS = [4, 16, 64, 256]; M = 50; REPS = 24; NEVAL = 500
SEED = 20261209


def eval_task_tables(args):
    xc, yc, fg = args
    loo, _, ferr = rbf_task_tables(xc, yc, f_grid=fg)
    return loo, ferr


def train_tables(args):
    xc, yc, xq, yq = args
    return rbf_task_tables(xc, yc, xq, yq)[1]


def replicate(args):
    n, r, ev = args
    rng = np.random.default_rng([SEED, n, r])
    tr = sample_tasks(rng, max(TS), n, M, BAND_Q, 1.0)
    Q = np.stack([train_tables((tr['xc'][t], tr['yc'][t], tr['xq'][t], tr['yq'][t]))
                  for t in range(max(TS))])
    Phic, Phiq = basis(tr['xc']), basis(tr['xq'])
    out = []
    for T in TS:
        ql = Q[:T].mean(0); i, j = np.unravel_index(np.nanargmin(ql), ql.shape)
        out.append(dict(n=n, rep=r, T=T, method='PT-RBF', risk=ev['E'][i, j],
                        ell=LGRID[i], gamma=GGRID[j]))
        th = fit_spectral_predictive(Phic[:T], tr['yc'][:T], Phiq[:T], tr['yq'][:T])
        bh = spectral_post_mean(ev['Phi'], ev['y'], th, 1.0)
        out.append(dict(n=n, rep=r, T=T, method='PT-Spec',
                        risk=np.mean(np.sum((bh - ev['beta']) ** 2, 1)),
                        theta_err=float(np.sum((th - pad(BAND_Q)) ** 2))))
        xa = np.concatenate([tr['xc'][:T], tr['xq'][:T]], 1)
        ya = np.concatenate([tr['yc'][:T], tr['yq'][:T]], 1)
        bm, s2 = fit_spectral_moments(xa, ya)
        bh = spectral_post_mean(ev['Phi'], ev['y'], bm, s2)
        out.append(dict(n=n, rep=r, T=T, method='MoM-Spec',
                        risk=np.mean(np.sum((bh - ev['beta']) ** 2, 1)),
                        theta_err=float(np.sum((bm - pad(BAND_Q)) ** 2)), s2=s2))
    return out


if __name__ == '__main__':
    rows = []
    with Pool(32) as pool:
        for n in NS:
            rng = np.random.default_rng([SEED, n, 999])
            ev = sample_tasks(rng, NEVAL, n, 1, BAND_Q, 1.0)
            fg = basis(XGRID) @ ev['beta'].T                    # 256 x NEVAL
            tabs = pool.map(eval_task_tables,
                            [(ev['xc'][t], ev['yc'][t], fg[:, t]) for t in range(NEVAL)])
            loo = np.stack([a for a, _ in tabs]); ferr = np.stack([b for _, b in tabs])
            co = np.array([ferr[t].ravel()[loo[t].argmin()] for t in range(NEVAL)])
            Phi = basis(ev['xc'])
            bo = spectral_post_mean(Phi, ev['yc'], pad(BAND_Q), 1.0)
            orc = np.sum((bo - ev['beta']) ** 2, 1)
            E = ferr.mean(0)
            i, j = np.unravel_index(E.argmin(), E.shape)
            rows.append(dict(n=n, T=0, method='Oracle', risk=orc.mean(), se=orc.std() / NEVAL ** .5))
            rows.append(dict(n=n, T=0, method='CO-RBF', risk=co.mean(), se=co.std() / NEVAL ** .5))
            rows.append(dict(n=n, T=np.inf, method='RBF-best', risk=E[i, j], ell=LGRID[i], gamma=GGRID[j]))
            evd = dict(E=E, Phi=Phi, y=ev['yc'], beta=ev['beta'])
            for res in pool.imap_unordered(replicate, [(n, r, evd) for r in range(REPS)]):
                rows += res
            print('done n', n, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}/expB_krr_raw.csv', index=False)
    orc = df[df.method == 'Oracle'].set_index('n').risk
    s = df.groupby(['n', 'T', 'method']).risk.agg(['mean', 'std', 'count']).reset_index()
    s['se'] = s['std'] / np.sqrt(s['count'])
    s['ratio'] = s['mean'] / s.n.map(orc)
    s.to_csv(f'{OUT}/expB_krr_summary.csv', index=False)
    pd.set_option('display.width', 200)
    print(s.to_string())
