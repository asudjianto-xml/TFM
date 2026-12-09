"""Experiment F: local adaptation on smooth and discontinuous 1-D functions.
Stationary KRR, global adaptive mixture, nonstationary KRR, fixed NW and bilateral NW,
all pretrained by the outer query loss; bias/variance from replicated noise, Stein
degrees of freedom and label-Jacobian variation."""
import os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import BAND_Q, basis, coord_var, XGRID

torch.set_default_dtype(torch.float64)
OUT = sys.argv[1] if len(sys.argv) > 1 else 'results'
N, M, T, NEVAL, S2, SEED = 100, 100, 256, 500, 0.5, 20261209
QUICK = bool(os.environ.get('QUICK'))
if QUICK:
    T, NEVAL = 16, 10
XG = torch.tensor(XGRID)


def draw(rng, k, jump=None):
    beta = rng.normal(size=(k, 20)) * np.sqrt(coord_var(BAND_Q))
    xc, xq = rng.uniform(size=(k, N)), rng.uniform(size=(k, M))
    has = rng.uniform(size=k) < 0.5 if jump is None else np.full(k, jump)
    J = np.full((k, 2), np.nan); H = np.zeros((k, 2))
    for t in np.where(has)[0]:
        nj = rng.integers(1, 3)
        J[t, :nj] = rng.uniform(0.1, 0.9, nj); H[t, :nj] = rng.choice([-1, 1], nj) * rng.uniform(2, 4, nj)
    def f(x):
        out = np.einsum('tnk,tk->tn', basis(x), beta)
        for j in range(2):
            out += H[:, j:j + 1] * (x > np.nan_to_num(J[:, j:j + 1], nan=2.0))
        return out
    fc, fq, fg = f(xc), f(xq), f(np.broadcast_to(XGRID, (k, 256)))
    return dict(xc=xc, xq=xq, fc=fc, fq=fq, fg=fg, J=J, has=has,
                yc=fc + rng.normal(size=fc.shape) * np.sqrt(S2), yq=fq + rng.normal(size=fq.shape) * np.sqrt(S2))


def ex(v, lo, hi):
    """Bounded positive parameter."""
    return torch.exp(v.clamp(np.log(lo), np.log(hi)))


def rbf(a, b, ell):
    return torch.exp(-(a[..., :, None] - b[..., None, :]) ** 2 / (2 * ell ** 2))


def solve(K, y, g):
    L = torch.linalg.cholesky(K + g * torch.eye(K.shape[-1]))
    return torch.cholesky_solve(y[..., None], L)[..., 0]


def noise_scale(xc, yc):
    o = torch.argsort(xc, -1); xs, ys = torch.gather(xc, -1, o), torch.gather(yc, -1, o)
    d2 = 0.5 * torch.diff(ys, dim=-1) ** 2
    return xs, d2, (torch.median(d2, -1).values / 0.4549).clamp_min(1e-6)


def local_rough(xc, yc, x, h=0.03):
    xs, d2, s2 = noise_scale(xc, yc)
    mid = 0.5 * (xs[..., 1:] + xs[..., :-1])
    w = torch.exp(-(x[..., :, None] - mid[..., None, :]) ** 2 / (2 * h ** 2))
    return torch.log(((w * d2[..., None, :]).sum(-1) / w.sum(-1).clamp_min(1e-12)) / s2[..., None])


# ---- predictors: p is a 1-D parameter tensor; return predictions at xq (batched over tasks)
def m_rbf(p, xc, yc, xq):
    ell, g = ex(p[0], 2e-3, 2.), ex(p[1], 1e-4, 1e2)
    return (rbf(xq, xc, ell) @ solve(rbf(xc, xc, ell), yc, g)[..., None])[..., 0]


def lagvar(xc, yc, lag):
    o = torch.argsort(xc, -1); ys = torch.gather(yc, -1, o)
    return 0.5 * ((ys[..., lag:] - ys[..., :-lag]) ** 2).mean(-1)


def m_mix(p, xc, yc, xq):
    ls, ll, g = ex(p[0], 2e-3, 2.), ex(p[1], 2e-3, 2.), ex(p[2], 1e-4, 1e2)
    s2 = yc.var(-1, unbiased=False)
    z = torch.stack([torch.ones_like(s2), torch.log(lagvar(xc, yc, 1) / s2), torch.log(lagvar(xc, yc, 3) / s2)], -1)
    a = torch.sigmoid((z @ p[3:6]).clamp(-30, 30))[..., None, None]
    K = lambda u, v: a * rbf(u, v, ls) + (1 - a) * rbf(u, v, ll)
    return (K(xq, xc) @ solve(K(xc, xc), yc, g)[..., None])[..., 0]


def m_ns(p, xc, yc, xq):
    ls, ll, g = ex(p[0], 2e-3, 2.), ex(p[1], 2e-3, 2.), ex(p[2], 1e-4, 1e2)
    sc = torch.sigmoid(p[3] + p[4] * local_rough(xc, yc, xc))
    sq = torch.sigmoid(p[3] + p[4] * local_rough(xc, yc, xq))
    def K(su, u, sv, v):
        return torch.sqrt(su[..., :, None] * sv[..., None, :]) * rbf(u, v, ls) + \
               torch.sqrt((1 - su)[..., :, None] * (1 - sv)[..., None, :]) * rbf(u, v, ll)
    return (K(sq, xq, sc, xc) @ solve(K(sc, xc, sc, xc), yc, g)[..., None])[..., 0]


def m_nw(p, xc, yc, xq):
    W = rbf(xq, xc, ex(p[0], 2e-3, 2.))
    return (W @ yc[..., None])[..., 0] / W.sum(-1).clamp_min(1e-300)


def m_bnw(p, xc, yc, xq):
    pilot = m_nw(p[1:2], xc, yc, xq)
    W = rbf(xq, xc, ex(p[0], 2e-3, 2.)) * torch.exp(-(pilot[..., :, None] - yc[..., None, :]) ** 2 / (2 * torch.exp(p[2]) ** 2))
    return (W @ yc[..., None])[..., 0] / W.sum(-1).clamp_min(1e-300)


METHODS = {'PT-RBF': (m_rbf, [np.log(.05), np.log(.5)]),
           'PT-mix-adapt': (m_mix, [np.log(.02), np.log(.08), np.log(.5), 0, 0, 0]),
           'PT-nonstationary': (m_ns, [np.log(.02), np.log(.08), np.log(.5), 0, 1.0]),
           'NW': (m_nw, [np.log(.02)]),
           'Bilateral-NW': (m_bnw, [np.log(.02), np.log(.02), np.log(1.0)])}


def fit(fn, p0, tr):
    p = torch.tensor(p0, dtype=torch.float64, requires_grad=True)
    xc, yc, xq, yq = (torch.tensor(tr[k]) for k in ['xc', 'yc', 'xq', 'yq'])
    opt = torch.optim.LBFGS([p], max_iter=150, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); loss = ((fn(p, xc, yc, xq) - yq) ** 2).mean(); loss.backward(); return loss
    opt.step(closure)
    return p.detach()


if __name__ == '__main__':
    torch.set_num_threads(16)
    rng = np.random.default_rng([SEED, 5])
    tr = draw(rng, T); ev = draw(rng, NEVAL)
    np.savez(f'{OUT}/expF_eval_tasks.npz', **{k: ev[k] for k in ['xc', 'yc', 'fg', 'J', 'has']})
    fits = {k: fit(fn, p0, tr) for k, (fn, p0) in METHODS.items()}
    for k, p in fits.items():
        print(k, np.round(p.numpy(), 3), flush=True)
    xc, yc = torch.tensor(ev['xc']), torch.tensor(ev['yc'])
    near = np.zeros((NEVAL, 256), bool)
    for j in range(2):
        near |= np.abs(XGRID[None] - np.nan_to_num(ev['J'][:, j:j + 1], nan=9)) < 0.03
    rows = []
    for k, (fn, _) in METHODS.items():
        with torch.no_grad():
            pg = fn(fits[k], xc, yc, XG.expand(NEVAL, -1)).numpy()
        e = (pg - ev['fg']) ** 2
        for t in range(NEVAL):
            rows.append(dict(method=k, task=t, jump=bool(ev['has'][t]), err=e[t].mean(),
                             err_near=e[t][near[t]].mean() if near[t].any() else np.nan,
                             err_away=e[t][~near[t]].mean()))
    pd.DataFrame(rows).to_csv(f'{OUT}/expF_eval_raw.csv', index=False)
    # ---- replicated-noise study: fixed functions and designs, R noise draws
    F_, R = (4, 3) if QUICK else (40, 50)
    rr = np.random.default_rng([SEED, 6])
    sm = draw(np.random.default_rng([SEED, 7]), F_ // 2, jump=False); jp = draw(np.random.default_rng([SEED, 8]), F_ // 2, jump=True)
    stud = {k: np.concatenate([sm[k], jp[k]]) for k in ['xc', 'fc', 'fg', 'has']}
    np.savez(f'{OUT}/expF_study_tasks.npz', **stud)
    noise = rr.normal(size=(R, F_, N)) * np.sqrt(S2)
    srows = []
    for k, (fn, _) in METHODS.items():
        P = np.empty((R, F_, 256)); Pc = np.empty((R, F_, N))
        xcs = torch.tensor(stud['xc'])
        for r in range(R):
            y = torch.tensor(stud['fc'] + noise[r])
            with torch.no_grad():
                P[r] = fn(fits[k], xcs, y, XG.expand(F_, -1)).numpy(); Pc[r] = fn(fits[k], xcs, y, xcs).numpy()
        bias2 = ((P.mean(0) - stud['fg']) ** 2).mean(1); var = P.var(0, ddof=1).mean(1)
        Y = stud['fc'][None] + noise
        df_mc = ((Pc - Pc.mean(0)) * (Y - Y.mean(0))).sum(0).sum(1) / (R - 1) / S2
        for t in range(F_):
            xt = torch.tensor(stud['xc'][t])
            Jm = [torch.autograd.functional.jacobian(lambda yy: fn(fits[k], xt, yy, xt),
                                                     torch.tensor(stud['fc'][t] + noise[r, t])) for r in (0, 1)]
            trJ = float(torch.trace(Jm[0])); jv = float(torch.linalg.norm(Jm[0] - Jm[1]) / torch.linalg.norm(Jm[0]))
            srows.append(dict(method=k, f=t, jump=bool(stud['has'][t]), bias2=bias2[t], var=var[t],
                              df_mc=df_mc[t], trJ=trJ, jac_var=jv))
        print('study', k, flush=True)
    np.save(f'{OUT}/expF_study_noise.npy', noise)
    S = pd.DataFrame(srows); S.to_csv(f'{OUT}/expF_study_raw.csv', index=False)
    E = pd.DataFrame(rows)
    summ = E.groupby(['method', 'jump'])[['err', 'err_near', 'err_away']].mean().unstack()
    print(summ.round(4).to_string())
    print(S.groupby(['method', 'jump'])[['bias2', 'var', 'df_mc', 'trJ', 'jac_var']].mean().round(4).to_string())
