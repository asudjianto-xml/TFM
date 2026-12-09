"""Experiment C: heterogeneous noise, SDM-style task filtering, context-adaptive
penalties and spectral deployment shift.

The filter replicates sdm/prior/filter.py::should_drop at commit 3141ce9 as used by
train/kumo/tabular/loader.py: ExtraTrees(25 trees, depth 6, bootstrap, OOB, seed 1)
fitted on the whole table; drop as trivial if OOB RMSE <= 0.05 x mean-baseline RMSE;
drop as unlearnable if the bootstrap (200 resamples, seed 0) p-value of a positive
mean improvement over the mean baseline is >= 0.05; the check is applied on the
first five attempts only, after which the sample is accepted."""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, pandas as pd, torch
from multiprocessing import Pool
from sklearn.ensemble import ExtraTreesRegressor
sys.path.insert(0, os.path.dirname(__file__))
from common import *

torch.set_num_threads(1)
OUT = sys.argv[1] if len(sys.argv) > 1 else 'results'
N, M, T, REPS, NEVAL = 50, 50, 256, 8, 1000
SEED = 20261209
noise = lambda rng, k: np.exp(rng.uniform(np.log(0.1), np.log(50.0), k))


def should_drop(x, y):
    probe = ExtraTreesRegressor(n_estimators=25, bootstrap=True, oob_score=True,
                                max_depth=6, random_state=1, n_jobs=1)
    probe.fit(x[:, None], y)
    oob = probe.oob_prediction_
    ok = np.isfinite(oob)
    pe = (y[ok] - oob[ok]) ** 2
    be = (y[ok] - y.mean()) ** 2
    if np.sqrt(pe.mean()) <= 0.05 * np.sqrt(be.mean()):
        return True                                            # trivial
    imp = be - pe
    idx = np.random.default_rng(0).integers(0, len(imp), (200, len(imp)))
    return float(np.mean(imp[idx].mean(1) <= 0.0)) >= 0.05    # unlearnable


def sample_filtered(rng, k, band):
    keep = {key: [] for key in ['beta', 's2', 'xc', 'xq', 'yc', 'yq']}
    attempts = []
    while len(keep['s2']) < k:
        for a in range(100):
            t = sample_tasks(rng, 1, N, M, band, noise)
            if np.std(t['yc'][0]) <= 0.1:
                continue
            if a < 5 and should_drop(np.r_[t['xc'][0], t['xq'][0]], np.r_[t['yc'][0], t['yq'][0]]):
                continue
            break
        attempts.append(a)
        for key in keep:
            keep[key].append(t[key][0])
    out = {key: np.stack(v) for key, v in keep.items()}
    out['attempts'] = np.array(attempts)
    return out


# ------------------------------------------------------------- evaluation
def risk_rbf(ev, ell, gam):
    gam = np.broadcast_to(gam, (len(ev['s2']),))
    out = np.empty(len(gam))
    Kg = None
    for t in range(len(gam)):
        x, y = ev['xc'][t], ev['yc'][t]
        a = np.linalg.solve(rbf(x, x, ell) + gam[t] * np.eye(len(x)), y)
        out[t] = np.mean((ev['fg'][t] - rbf(XGRID, x, ell) @ a) ** 2)
    return out


def risk_spec(ev, theta, gam):
    bh = spectral_post_mean(ev['Phi'], ev['yc'], theta, gam)
    return np.sum((bh - ev['beta']) ** 2, 1)


def fit_all(tr):
    """Fit the four pretrained estimators on one training sample."""
    logV = np.log(nn_variogram(tr['xc'], tr['yc']))
    res = {}
    tabs = [rbf_task_tables(tr['xc'][t], tr['yc'][t], tr['xq'][t], tr['yq'][t])[1]
            for t in range(len(logV))]
    ql = np.mean(tabs, 0); i, j = np.unravel_index(ql.argmin(), ql.shape)
    res['PT-RBF'] = dict(ell=LGRID[i], gamma=GGRID[j])
    best = None
    for ell in LGRID:
        caches = [rbf_eig_cache(tr['xc'][t], tr['yc'][t], tr['xq'][t], ell) for t in range(len(logV))]
        d, f = fit_adaptive_gamma(caches, tr['yq'], logV, x0=(np.log(GGRID[j]), 0.0))
        if best is None or f < best[0]:
            best = (f, ell, d)
    res['PT-RBF-adapt'] = dict(ell=best[1], d=best[2])
    Pc, Pq = basis(tr['xc']), basis(tr['xq'])
    res['PT-Spec'] = dict(theta=fit_spectral_predictive(Pc, tr['yc'], Pq, tr['yq']))
    th = fit_spectral_predictive(Pc, tr['yc'], Pq, tr['yq'], logV=logV)
    res['PT-Spec-adapt'] = dict(theta=th[:-1], d1=th[-1])
    return res


def evaluate(fits, ev):
    logV = np.log(nn_variogram(ev['xc'], ev['yc']))
    f = fits
    return {'PT-RBF': risk_rbf(ev, f['PT-RBF']['ell'], f['PT-RBF']['gamma']),
            'PT-RBF-adapt': risk_rbf(ev, f['PT-RBF-adapt']['ell'],
                                     np.exp(f['PT-RBF-adapt']['d'][0] + f['PT-RBF-adapt']['d'][1] * logV)),
            'PT-Spec': risk_spec(ev, f['PT-Spec']['theta'], 1.0),
            'PT-Spec-adapt': risk_spec(ev, f['PT-Spec-adapt']['theta'],
                                       np.exp(f['PT-Spec-adapt']['d1'] * logV))}


def co_rbf_task(args):
    x, y, fg = args
    loo, _, ferr = rbf_task_tables(x, y, f_grid=fg)
    return ferr.ravel()[loo.argmin()]


def replicate(args):
    r, evs = args
    rng = np.random.default_rng([SEED, r])
    out, meta = [], []
    for src in ['unfiltered', 'filtered']:
        tr = sample_filtered(rng, T, BAND_Q) if src == 'filtered' else sample_tasks(rng, T, N, M, BAND_Q, noise)
        fits = fit_all(tr)
        meta.append(dict(rep=r, train=src, median_s2=float(np.median(tr['s2'])),
                         frac_s2_gt10=float(np.mean(tr['s2'] > 10)),
                         mean_attempts=float(np.mean(tr.get('attempts', np.zeros(1)) + 1)),
                         rbf_ell=fits['PT-RBF']['ell'], rbf_gamma=fits['PT-RBF']['gamma'],
                         adapt_d0=fits['PT-RBF-adapt']['d'][0], adapt_d1=fits['PT-RBF-adapt']['d'][1],
                         spec_theta=';'.join(f'{v:.4g}' for v in fits['PT-Spec']['theta']),
                         spec_adapt_d1=fits['PT-Spec-adapt']['d1']))
        for dname, ev in evs.items():
            for meth, rk in evaluate(fits, ev).items():
                out.append(dict(rep=r, train=src, deploy=dname, method=meth, risks=rk))
    return out, meta


def make_eval(rng, band):
    ev = sample_tasks(rng, NEVAL, N, 1, band, noise)
    ev['fg'] = (basis(XGRID) @ ev['beta'].T).T
    ev['Phi'] = basis(ev['xc'])
    return ev


if __name__ == '__main__':
    rng = np.random.default_rng([SEED, 777])
    evs = {'P': make_eval(rng, BAND_Q), 'P-shift': make_eval(rng, BAND_SHIFT)}
    with Pool(32) as pool:
        # acceptance diagnostics: one checked attempt on fresh unfiltered tasks
        diag = sample_tasks(rng, 3000, N, M, BAND_Q, noise)
        drops = np.array(pool.starmap(should_drop, [(np.r_[diag['xc'][t], diag['xq'][t]],
                                                     np.r_[diag['yc'][t], diag['yq'][t]]) for t in range(3000)]))
        pd.DataFrame(dict(s2=diag['s2'], dropped=drops)).to_csv(f'{OUT}/expC_filter_diag.csv', index=False)
        base = {}
        for dname, ev in evs.items():
            base[(dname, 'Oracle')] = risk_spec(ev, pad(BAND_Q if dname == 'P' else BAND_SHIFT), ev['s2'])
            base[(dname, 'CO-RBF')] = np.array(pool.map(co_rbf_task, [(ev['xc'][t], ev['yc'][t], ev['fg'][t])
                                                                      for t in range(NEVAL)]))
        results = pool.map(replicate, [(r, evs) for r in range(REPS)])
    rows = [x for o, _ in results for x in o]
    meta = pd.DataFrame([x for _, m in results for x in m])
    meta.to_csv(f'{OUT}/expC_fits.csv', index=False)
    # summarise: mean risk / mean oracle risk, overall and by noise tercile of the deployment task
    summ = []
    for dname, ev in evs.items():
        orc = base[(dname, 'Oracle')]
        terc = np.digitize(np.log(ev['s2']), np.quantile(np.log(ev['s2']), [1 / 3, 2 / 3]))
        def add(train, meth, rk_list):
            rk = np.array(rk_list)                                # reps x NEVAL
            d = dict(deploy=dname, train=train, method=meth)
            ratios = rk.mean(1) / orc.mean()
            d['ratio'] = ratios.mean(); d['ratio_se'] = ratios.std() / np.sqrt(len(ratios))
            for k, nm in enumerate(['low', 'mid', 'high']):
                d[f'ratio_{nm}'] = np.mean(rk[:, terc == k].mean(1) / orc[terc == k].mean())
            summ.append(d)
        add('-', 'Oracle', [orc]); add('-', 'CO-RBF', [base[(dname, 'CO-RBF')]])
        for train in ['unfiltered', 'filtered']:
            for meth in ['PT-RBF', 'PT-RBF-adapt', 'PT-Spec', 'PT-Spec-adapt']:
                add(train, meth, [x['risks'] for x in rows
                                  if x['deploy'] == dname and x['train'] == train and x['method'] == meth])
        summ.append(dict(deploy=dname, train='-', method='oracle_risk', ratio=orc.mean()))
    S = pd.DataFrame(summ)
    S.to_csv(f'{OUT}/expC_summary.csv', index=False)
    pd.set_option('display.width', 250)
    print(S.round(4).to_string())
    print(meta.drop(columns='spec_theta').groupby('train').mean(numeric_only=True).round(4).to_string())
    dd = pd.read_csv(f'{OUT}/expC_filter_diag.csv')
    dd['bin'] = pd.cut(np.log10(dd.s2), [-1, 0, 0.5, 1, 1.35, 1.7])
    print(dd.groupby('bin', observed=True).dropped.mean())
