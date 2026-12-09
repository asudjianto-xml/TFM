"""Experiment E: heterogeneous multivariate task families (d = 4)."""
import os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from multi import *

OUT = sys.argv[1] if len(sys.argv) > 1 else 'results'
D, N_CTX, M_Q, T, NEVAL, REPS = 4, 100, 100, 384, 600, 3
FAM = ['linear', 'additive', 'interaction', 'local', 'partition']
SEED = 20261209


def draw_f(rng, fam, X):
    d = X.shape[1]
    if fam == 'linear':
        f = X @ rng.normal(size=d)
    elif fam == 'additive':
        a, w, p = rng.normal(size=d), rng.uniform(1, 3, d), rng.uniform(0, 2 * np.pi, d)
        f = (a * np.sin(w * X + p)).sum(1)
    elif fam == 'interaction':
        f = np.zeros(len(X))
        for _ in range(2):
            j, k = rng.choice(d, 2, replace=False)
            f += rng.normal() * X[:, j] * X[:, k]
    elif fam == 'local':
        W = rng.normal(size=(50, d)) / 0.5
        f = np.cos(X @ W.T + rng.uniform(0, 2 * np.pi, 50)) @ rng.normal(size=50)
    else:  # partition: random depth-3 axis-aligned tree
        leaf = np.zeros(len(X), dtype=int)
        for lev in range(3):
            feats = rng.integers(d, size=2 ** lev); thr = rng.uniform(-1, 1, 2 ** lev)
            leaf = 2 * leaf + (X[np.arange(len(X)), feats[leaf]] > thr[leaf])
        f = rng.normal(size=8)[leaf]
    f = f - f.mean()
    return f / max(f.std(), 1e-8)


def make_tasks(rng, k, fams):
    Ks, ys, fs, fam_id, Xs = [], [], [], [], []
    for i in range(k):
        fam = fams[i % len(fams)]
        X = rng.uniform(-np.sqrt(3), np.sqrt(3), size=(N_CTX + M_Q, D))
        f = draw_f(rng, fam, X)
        s2 = np.exp(rng.uniform(np.log(0.02), np.log(1.0)))
        y = f + rng.normal(size=len(f)) * np.sqrt(s2)
        c = y[:N_CTX].mean()
        Ks.append(candidate_kernels(X, N_CTX, rng)); ys.append(y - c); fs.append(f - c)
        fam_id.append(FAM.index(fam)); Xs.append(X)
    return dict(K=torch.stack(Ks), y=torch.tensor(np.array(ys)), f=torch.tensor(np.array(fs)),
                fam=np.array(fam_id), X=np.array(Xs))


def lat(pred, ev):
    return ((pred - ev['f'][:, N_CTX:]) ** 2).mean(1).numpy()


if __name__ == '__main__':
    torch.set_num_threads(16)
    rng = np.random.default_rng([SEED, 1])
    ev = make_tasks(rng, NEVAL, FAM)
    np.savez(f'{OUT}/expE_eval_tasks.npz', X=ev['X'], y=ev['y'].numpy(), f=ev['f'].numpy(),
             fam=ev['fam'], n=N_CTX)
    rows, wrows = [], []
    def rec(rep, meth, err):
        for i, e in enumerate(err):
            rows.append(dict(rep=rep, method=meth, task=i, family=FAM[ev['fam'][i]], err=e))
    co, r_sel = context_only(ev['K'], ev['y'], N_CTX)
    rec(-1, 'CO-select', lat(co, ev))
    for rep in range(REPS):
        t0 = time.time()
        tr = make_tasks(np.random.default_rng([SEED, 100 + rep]), T, FAM)
        p1 = pt_single(tr['K'], tr['y'], N_CTX)
        rec(rep, 'PT-single', lat(apply_single(ev['K'], ev['y'], N_CTX, p1), ev))
        pm = pt_mix(tr['K'], tr['y'], N_CTX)
        with torch.no_grad():
            rec(rep, 'PT-mix', lat(mix_pred(ev['K'], ev['y'], N_CTX, pm['a'], torch.tensor(pm['log_g'])), ev))
        pa = pt_agg(tr['K'], tr['y'], N_CTX, p1['best_g'])
        with torch.no_grad():
            pr, w = agg_pred(agg_cache(ev['K'], ev['y'], N_CTX), pa['log_g'], pa['pi'], torch.tensor(pa['log_t']))
        rec(rep, 'PT-LOO-agg', lat(pr, ev))
        for i in range(NEVAL):
            wrows.append(dict(rep=rep, family=FAM[ev['fam'][i]], **{KNAMES[r]: float(w[i, r]) for r in range(5)}))
        ztr = adapt_z(tr['K'], tr['y'], N_CTX, p1['best_g'])
        pd_ = pt_adapt(tr['K'], tr['y'], N_CTX, ztr, pm)
        with torch.no_grad():
            zev = adapt_z(ev['K'], ev['y'], N_CTX, p1['best_g'])
            rec(rep, 'PT-adapt-mix', lat(adapt_pred(ev['K'], ev['y'], N_CTX, zev, pd_['C'], pd_['d']), ev))
        # family-informed benchmark: a separate PT-mix per family, applied with the true label
        err = np.empty(NEVAL)
        for k, fam in enumerate(FAM):
            sel = torch.tensor(tr['fam'] == k)
            pk = pt_mix(tr['K'][sel], tr['y'][sel], N_CTX)
            se = ev['fam'] == k
            with torch.no_grad():
                err[se] = lat(mix_pred(ev['K'][se], ev['y'][se], N_CTX, pk['a'], torch.tensor(pk['log_g'])),
                              dict(f=ev['f'][se]))
        rec(rep, 'Family-PT-mix', err)
        print(f'rep {rep} {time.time() - t0:.0f}s gamma_r={np.round(torch.exp(pa["log_g"]).numpy(), 3)} '
              f'pi={np.round(torch.softmax(pa["pi"], 0).numpy(), 2)} temp={np.exp(pa["log_t"]):.3f} '
              f'mix_a={np.round(torch.softmax(pm["a"], 0).numpy(), 2)} g={np.exp(pm["log_g"]):.3f}', flush=True)
    df = pd.DataFrame(rows); df.to_csv(f'{OUT}/expE_raw.csv', index=False)
    pd.DataFrame(wrows).groupby('family').mean(numeric_only=True).drop(columns='rep').to_csv(f'{OUT}/expE_weights.csv')
    s = df.groupby(['method', 'family']).err.mean().unstack()
    s['all'] = df.groupby('method').err.mean()
    s.to_csv(f'{OUT}/expE_summary.csv')
    pd.set_option('display.width', 200)
    print(s.round(4).to_string())
    print(pd.read_csv(f'{OUT}/expE_weights.csv').round(3).to_string())
    print('CO selected kernel by family:\n', pd.crosstab(ev['fam'], r_sel.numpy()))
