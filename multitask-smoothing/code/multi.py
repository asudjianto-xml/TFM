"""Multivariate candidate kernels and pretrained KRR procedures (torch, float64, batched
over tasks that share context size n and query size m)."""
import itertools
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
KNAMES = ['linear', 'additive', 'interaction', 'rbf', 'partition']
GAMMAS = torch.tensor(np.geomspace(1e-3, 1e2, 16))
LG_MIN, LG_MAX = np.log(1e-4), np.log(1e3)


def _rbf1(X, ell):  # per-coordinate kernels, X: N x d -> d x N x N
    D = X.T[:, :, None] - X.T[:, None, :]
    return torch.exp(-D ** 2 / (2 * ell ** 2))


def partition_kernel(X, n, rng, trees=100, depth=3):
    """Average of same-leaf indicators over random axis-aligned trees whose split
    features and thresholds are drawn from the context covariates only (PSD)."""
    N, d = X.shape
    Xn = X.numpy()
    K = np.zeros((N, N))
    for _ in range(trees):
        leaf = np.zeros(N, dtype=np.int64)
        for lev in range(depth):
            feats = rng.integers(d, size=2 ** lev)
            thr_node = np.array([np.quantile(Xn[:n, feats[k]], rng.uniform(.2, .8)) for k in range(2 ** lev)])
            leaf = 2 * leaf + (Xn[np.arange(N), feats[leaf]] > thr_node[leaf])
        K += leaf[:, None] == leaf[None, :]
    return torch.tensor(K / trees)


def candidate_kernels(X, n, rng, ell_add=0.7, ell_int=1.0, ell_rbf=0.7):
    """X: N x d standardized (context rows first). Returns R x N x N, each scaled to unit
    mean context diagonal."""
    X = torch.as_tensor(X, dtype=torch.float64)
    N, d = X.shape
    Kl = X @ X.T / d
    A = _rbf1(X, ell_add); Ka = A.mean(0)
    if d > 1:
        B = _rbf1(X, ell_int); S = B.sum(0)
        Ki = (S ** 2 - (B ** 2).sum(0)) / (d * (d - 1))
    else:
        Ki = Ka.clone()
    Kr = torch.exp(-torch.cdist(X, X) ** 2 / (2 * ell_rbf ** 2 * d))
    Kp = partition_kernel(X, n, rng)
    K = torch.stack([Kl, Ka, Ki, Kr, Kp])
    return K / K[:, torch.arange(n), torch.arange(n)].mean(1).clamp_min(1e-8)[:, None, None]


# ------------------------------------------------------------------ basic KRR
def split(K, n):
    return K[..., :n, :n], K[..., n:, :n]


def krr(Kcc, Kqc, y, gam):
    """Kcc: ... n n, y: ... n, gam broadcastable to ... -> query predictions ... m."""
    n = Kcc.shape[-1]
    A = Kcc + gam[..., None, None] * torch.eye(n)
    L = torch.linalg.cholesky(A)
    a = torch.cholesky_solve(y[..., None], L)
    return (Kqc @ a)[..., 0]


def loo_and_pred(Kcc, Kqc, y, gam):
    """Exact LOO MSE on context and query predictions."""
    n = Kcc.shape[-1]
    Ainv = torch.linalg.inv(Kcc + gam[..., None, None] * torch.eye(n))
    a = (Ainv @ y[..., None])[..., 0]
    loo = ((a / torch.diagonal(Ainv, dim1=-2, dim2=-1)) ** 2).mean(-1)
    return loo, (Kqc @ a[..., None])[..., 0]


def eig_tables(Kcc, Kqc, y, gammas=GAMMAS):
    """For all gammas: LOO MSE (... G) and query predictions (... m G)."""
    lam, U = torch.linalg.eigh(Kcc)
    lam = lam.clamp_min(0)
    W = 1 / (lam[..., :, None] + gammas)                       # ... n G
    Uy = (U.transpose(-1, -2) @ y[..., None])                  # ... n 1
    C = W * Uy
    alpha = U @ C                                              # ... n G
    dA = (U ** 2) @ W
    loo = ((alpha / dA) ** 2).mean(-2)
    pred = Kqc @ alpha                                         # ... m G
    return loo, pred


# --------------------------------------------------------------- procedures
def context_only(K, y, n):
    """Per task: choose kernel and gamma by exact LOO. K: T R N N, y: T N -> T m."""
    Kcc, Kqc = split(K, n)
    loo, pred = eig_tables(Kcc, Kqc, y[:, None, :n].expand(-1, K.shape[1], -1))
    T, R, G = loo.shape
    idx = loo.reshape(T, -1).argmin(1)
    r, g = idx // G, idx % G
    return pred[torch.arange(T), r, :, g], r


def pt_single(K, y, n):
    Kcc, Kqc = split(K, n)
    _, pred = eig_tables(Kcc, Kqc, y[:, None, :n].expand(-1, K.shape[1], -1))
    err = ((pred - y[:, None, n:, None]) ** 2).mean((0, 2))   # R G
    r, g = np.unravel_index(int(err.argmin()), err.shape)
    best_g = GAMMAS[err.argmin(1)]                             # per-kernel best gamma
    return dict(r=int(r), gamma=float(GAMMAS[g]), best_g=best_g)


def apply_single(K, y, n, p):
    Kcc, Kqc = split(K[:, p['r']], n)
    return krr(Kcc, Kqc, y[:, :n], torch.tensor(p['gamma']).expand(K.shape[0]))


def _lbfgs(params, closure, iters=60):
    opt = torch.optim.LBFGS(params, max_iter=iters, line_search_fn='strong_wolfe')
    opt.step(closure)


def mix_pred(K, y, n, a_logits, log_g):
    """a_logits: R or T R ; log_g: scalar or T."""
    a = torch.softmax(a_logits, -1)
    if a.dim() == 1:
        a = a.expand(K.shape[0], -1)
    Km = (a[:, :, None, None] * K).sum(1)
    Kcc, Kqc = split(Km, n)
    return krr(Kcc, Kqc, y[:, :n], torch.exp(log_g.clamp(LG_MIN, LG_MAX)).expand(K.shape[0]))


def pt_mix(K, y, n, init=None):
    R = K.shape[1]
    a = torch.zeros(R, requires_grad=True); lg = torch.tensor(np.log(0.1), requires_grad=True)
    if init is not None:
        a.data[:] = init['a']; lg.data.fill_(init['log_g'])
    def closure():
        for p in (a, lg): p.grad = None
        loss = ((mix_pred(K, y, n, a, lg) - y[:, n:]) ** 2).mean()
        loss.backward(); return loss
    _lbfgs([a, lg], closure)
    return dict(a=a.detach(), log_g=float(lg))


def loo_features(K, y, n, best_g):
    """Context-only statistics z(D): log LOO_r / s_y^2 at reference penalties, per kernel."""
    Kcc, Kqc = split(K, n)
    yc = y[:, None, :n].expand(-1, K.shape[1], -1)
    loo, pred = loo_and_pred(Kcc, Kqc, yc, best_g.expand(K.shape[0], -1))
    s2 = y[:, :n].var(-1, unbiased=False).clamp_min(1e-8)
    return torch.log(loo / s2[:, None]), pred


def agg_cache(K, y, n):
    """Eigendecompositions of every candidate context kernel, reused for any penalty."""
    Kcc, Kqc = split(K, n)
    lam, U = torch.linalg.eigh(Kcc)
    yc = y[:, None, :n].expand(-1, K.shape[1], -1)
    return dict(lam=lam.clamp_min(0), U2=U ** 2, Uy=(U.transpose(-1, -2) @ yc[..., None])[..., 0],
                U=U, KqU=Kqc @ U, s2=y[:, :n].var(-1, unbiased=False).clamp_min(1e-8))


def agg_pred(c, log_g, pi, log_t):
    """Exponential-weights aggregation of candidate KRR fits using exact LOO residuals:
    alpha = U diag(1/(lam+g)) U^T y, diag(A) = U^2 1/(lam+g)."""
    g = torch.exp(log_g.clamp(LG_MIN, LG_MAX))                       # R
    w = 1 / (c['lam'] + g[None, :, None])                             # T R n
    coef = c['Uy'] * w
    alpha = (c['U'] @ coef[..., None])[..., 0]
    dA = (c['U2'] @ w[..., None])[..., 0]
    loo = ((alpha / dA) ** 2).mean(-1)                                # T R
    pred = (c['KqU'] @ coef[..., None])[..., 0]                       # T R m
    wt = torch.softmax(pi - loo / c['s2'][:, None] / torch.exp(log_t), -1)
    return (wt[:, :, None] * pred).sum(1), wt


def pt_agg(K, y, n, best_g):
    R = K.shape[1]
    c = agg_cache(K, y, n)
    lg = torch.log(best_g).clone().requires_grad_(True)
    pi = torch.zeros(R, requires_grad=True); lt = torch.tensor(np.log(0.05), requires_grad=True)
    def closure():
        for p in (lg, pi, lt): p.grad = None
        loss = ((agg_pred(c, lg, pi, lt)[0] - y[:, n:]) ** 2).mean()
        loss.backward(); return loss
    _lbfgs([lg, pi, lt], closure)
    return dict(log_g=lg.detach(), pi=pi.detach(), log_t=float(lt))


def adapt_z(K, y, n, best_g, extra=None):
    z, _ = loo_features(K, y, n, best_g)
    cols = [torch.ones(K.shape[0], 1), z]
    if extra is not None:
        cols.append(extra)
    return torch.cat(cols, 1)


def adapt_pred(K, y, n, z, Cm, dv):
    return mix_pred(K, y, n, z @ Cm.T, z @ dv)


def pt_adapt(K, y, n, z, init):
    R, Z = K.shape[1], z.shape[1]
    Cm = torch.zeros(R, Z); Cm[:, 0] = init['a']; Cm.requires_grad_(True)
    dv = torch.zeros(Z); dv[0] = init['log_g']; dv.requires_grad_(True)
    def closure():
        for p in (Cm, dv): p.grad = None
        loss = ((adapt_pred(K, y, n, z, Cm, dv) - y[:, n:]) ** 2).mean() + 1e-4 * (Cm[:, 1:] ** 2).sum()
        loss.backward(); return loss
    _lbfgs([Cm, dv], closure, iters=100)
    return dict(C=Cm.detach(), d=dv.detach())
