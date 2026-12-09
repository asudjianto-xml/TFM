"""Experiment G: KRR procedures pretrained on tasks from the real SDM generator,
with and without the loader's ExtraTrees filter, evaluated on filtered and
unfiltered SDM tasks.  Loss: query MSE of the context-standardized target."""
import os, sys, time, pickle
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from multi import *
from sdm_tasks import sample_many

OUT = sys.argv[1] if len(sys.argv) > 1 else 'results'
ROWS, NCTX, T, NEVAL, SEED = 256, 128, 256, 300, 20261209
if os.environ.get('QUICK'):
    T, NEVAL = 12, 8


def build(tasks, seed):
    rng = np.random.default_rng(seed)
    K = torch.stack([candidate_kernels(t['X'], NCTX, rng) for t in tasks])
    y = torch.tensor(np.array([t['y'] for t in tasks]))
    logd = torch.log(torch.tensor([float(t['d']) for t in tasks]))[:, None]
    return dict(K=K, y=y, logd=logd)


def qerr(pred, D):
    return ((pred - D['y'][:, NCTX:]) ** 2).mean(1).numpy()


if __name__ == '__main__':
    torch.set_num_threads(16)
    t0 = time.time()
    raw = {}
    for name, filt, s in [('train-filtered', True, 1), ('train-unfiltered', False, 2),
                          ('eval-filtered', True, 3), ('eval-unfiltered', False, 4)]:
        k = T if name.startswith('train') else NEVAL
        raw[name] = sample_many(k, SEED + s, ROWS, NCTX, use_filter=filt)
        print(name, f'{time.time() - t0:.0f}s', flush=True)
    with open(f'{OUT}/expG_tasks.pkl', 'wb') as fh:
        pickle.dump({k: v for k, v in raw.items() if k.startswith('eval')}, fh)
    meta = []
    for name, ts in raw.items():
        for t in ts:
            meta.append(dict(set=name, d=t['d'], attempts=t['attempts'], ncat=int(t['cat'].sum()),
                             missing=float(np.mean(~np.isfinite(t['raw_X'])))))
    pd.DataFrame(meta).to_csv(f'{OUT}/expG_meta.csv', index=False)
    data = {k: build(v, SEED + i) for i, (k, v) in enumerate(raw.items())}
    print('kernels', f'{time.time() - t0:.0f}s', flush=True)
    rows, fitrows = [], []
    for dname in ['eval-filtered', 'eval-unfiltered']:
        D = data[dname]
        co, rsel = context_only(D['K'], D['y'], NCTX)
        for i, e in enumerate(qerr(co, D)):
            rows.append(dict(deploy=dname, train='-', method='CO-select', task=i, err=e))
        for i, e in enumerate(((D['y'][:, NCTX:]) ** 2).mean(1).numpy()):
            rows.append(dict(deploy=dname, train='-', method='Context-mean', task=i, err=e))
        # per-task difficulty proxy: best context LOO / context variance
        Kcc, Kqc = split(D['K'], NCTX)
        loo, _ = eig_tables(Kcc, Kqc, D['y'][:, None, :NCTX].expand(-1, 5, -1))
        for i, v in enumerate(loo.reshape(len(loo), -1).min(1).values.numpy()):
            fitrows.append(dict(set=dname, task=i, loo_ratio=v, sel_kernel=KNAMES[int(rsel[i])]))
    for tname in ['train-filtered', 'train-unfiltered']:
        Tr = data[tname]
        p1 = pt_single(Tr['K'], Tr['y'], NCTX)
        pm = pt_mix(Tr['K'], Tr['y'], NCTX)
        pa = pt_agg(Tr['K'], Tr['y'], NCTX, p1['best_g'])
        ztr = adapt_z(Tr['K'], Tr['y'], NCTX, p1['best_g'], Tr['logd'])
        pd_ = pt_adapt(Tr['K'], Tr['y'], NCTX, ztr, pm)
        print(tname, 'single', KNAMES[p1['r']], p1['gamma'], 'mix', np.round(torch.softmax(pm['a'], 0).numpy(), 2),
              np.exp(pm['log_g']), 'agg', np.round(torch.exp(pa['log_g']).numpy(), 3), np.exp(pa['log_t']), flush=True)
        fitrows.append(dict(set=tname, single_kernel=KNAMES[p1['r']], single_gamma=p1['gamma'],
                            mix_gamma=float(np.exp(pm['log_g'])),
                            **{f'mix_{KNAMES[r]}': float(torch.softmax(pm['a'], 0)[r]) for r in range(5)}))
        for dname in ['eval-filtered', 'eval-unfiltered']:
            D = data[dname]
            with torch.no_grad():
                preds = {'PT-single': apply_single(D['K'], D['y'], NCTX, p1),
                         'PT-mix': mix_pred(D['K'], D['y'], NCTX, pm['a'], torch.tensor(pm['log_g'])),
                         'PT-LOO-agg': agg_pred(agg_cache(D['K'], D['y'], NCTX), pa['log_g'], pa['pi'], torch.tensor(pa['log_t']))[0],
                         'PT-adapt-mix': adapt_pred(D['K'], D['y'], NCTX,
                                                    adapt_z(D['K'], D['y'], NCTX, p1['best_g'], D['logd']), pd_['C'], pd_['d'])}
            for meth, pr in preds.items():
                for i, e in enumerate(qerr(pr, D)):
                    rows.append(dict(deploy=dname, train=tname.replace('train-', ''), method=meth, task=i, err=e))
    df = pd.DataFrame(rows); df.to_csv(f'{OUT}/expG_raw.csv', index=False)
    pd.DataFrame(fitrows).to_csv(f'{OUT}/expG_fits.csv', index=False)
    s = df.groupby(['method', 'train', 'deploy']).err.agg(['mean', 'median']).unstack()
    pd.set_option('display.width', 200)
    print(s.round(4).to_string())
    m = pd.DataFrame(meta)
    print(m.groupby('set').agg(d=('d', 'mean'), bypass=('attempts', lambda a: np.mean(a >= 5)),
                               first=('attempts', lambda a: np.mean(a == 0)), missing=('missing', 'mean')))
    f = pd.DataFrame(fitrows)
    print(f.groupby('set').loo_ratio.describe())
