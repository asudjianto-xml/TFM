"""Shared utilities for the multitask-smoothing experiments.

Function prior: f(x) = sum_k sqrt2 (a_k cos 2pi k x + c_k sin 2pi k x), with
independent centred Gaussian coefficients of variance b_k (same for a_k, c_k).
The real trigonometric basis is orthonormal in L2[0,1], so integrated squared
function error equals squared coefficient error.
"""
import numpy as np
import torch
from scipy.optimize import minimize, nnls

KMAX = 10                     # frequencies available to the spectral family
BAND_Q = np.array([1, 1, .03, .03, .3, .3])          # synthetic spectrum
BAND_SHIFT = np.array([1, 1, .3, .3, .03, .03])      # deployment shift: bands swapped
XGRID = (np.arange(256) + 0.5) / 256                 # evaluation grid
LGRID = np.geomspace(0.01, 0.5, 12)                  # RBF lengthscales
GGRID = np.geomspace(1e-3, 3e2, 24)                  # RBF penalties


def pad(b, K=KMAX):
    out = np.zeros(K)
    out[:len(b)] = b
    return out


def basis(x, K=KMAX):
    k = np.arange(1, K + 1)
    a = 2 * np.pi * np.multiply.outer(x, k)
    out = np.empty(x.shape + (2 * K,))
    out[..., 0::2] = np.sqrt(2) * np.cos(a)
    out[..., 1::2] = np.sqrt(2) * np.sin(a)
    return out


def coord_var(b, K=KMAX):
    return np.repeat(pad(b, K), 2)


def sample_tasks(rng, T, n, m, b, noise_var, K=KMAX):
    """noise_var: scalar or callable rng,T -> array of per-task variances."""
    beta = rng.normal(size=(T, 2 * K)) * np.sqrt(coord_var(b, K))
    s2 = noise_var(rng, T) if callable(noise_var) else np.full(T, float(noise_var))
    xc = rng.uniform(size=(T, n))
    xq = rng.uniform(size=(T, m))
    fc = np.einsum('tnk,tk->tn', basis(xc, K), beta)
    fq = np.einsum('tnk,tk->tn', basis(xq, K), beta)
    yc = fc + rng.normal(size=(T, n)) * np.sqrt(s2)[:, None]
    yq = fq + rng.normal(size=(T, m)) * np.sqrt(s2)[:, None]
    return dict(beta=beta, s2=s2, xc=xc, xq=xq, yc=yc, yq=yq)


def nn_variogram(x, y):
    """Nearest-neighbour semivariogram of sorted 1-D context, per task."""
    o = np.argsort(x, axis=-1)
    ys = np.take_along_axis(y, o, -1)
    return 0.5 * np.mean(np.diff(ys, axis=-1) ** 2, axis=-1)


# ----------------------------------------------------------------- RBF KRR
def rbf(a, b, ell):
    return np.exp(-(a[:, None] - b[None, :]) ** 2 / (2 * ell ** 2))


def rbf_task_tables(x, y, xq=None, yq=None, f_grid=None, lgrid=LGRID, ggrid=GGRID):
    """For one task, over the (ell, gamma) grid return
       loo[l,g]   exact leave-one-out MSE on context,
       qloss[l,g] mean squared query error (if xq given),
       ferr[l,g]  integrated latent-function error on XGRID (if f_grid given)."""
    L, G = len(lgrid), len(ggrid)
    loo = np.empty((L, G)); qloss = np.full((L, G), np.nan); ferr = np.full((L, G), np.nan)
    for i, ell in enumerate(lgrid):
        lam, U = np.linalg.eigh(rbf(x, x, ell))
        lam = np.clip(lam, 0, None)
        W = 1.0 / (lam[:, None] + ggrid[None, :])            # n x G
        Uy = U.T @ y
        C = W * Uy[:, None]                                    # n x G
        alpha = U @ C
        dA = (U ** 2) @ W
        loo[i] = np.mean((alpha / dA) ** 2, axis=0)
        if xq is not None:
            P = (rbf(xq, x, ell) @ U) @ C
            qloss[i] = np.mean((yq[:, None] - P) ** 2, axis=0)
        if f_grid is not None:
            P = (rbf(XGRID, x, ell) @ U) @ C
            ferr[i] = np.mean((f_grid[:, None] - P) ** 2, axis=0)
    return loo, qloss, ferr


def rbf_eig_cache(x, y, xq, ell):
    """Per-task pieces for fast prediction at arbitrary gamma: pred = M @ 1/(lam+gamma)."""
    lam, U = np.linalg.eigh(rbf(x, x, ell))
    lam = np.clip(lam, 0, None)
    Uy = U.T @ y
    M = (rbf(xq, x, ell) @ U) * Uy[None, :]
    return lam, M


def fit_adaptive_gamma(caches, yqs, logV, x0=(0.0, 0.0)):
    """Minimise mean query loss over (d0,d1), gamma_t = exp(d0 + d1 log V_t)."""
    def obj(d):
        g = np.exp(np.clip(d[0] + d[1] * logV, -12, 12))
        tot = 0.0; grad = np.zeros(2)
        for t, (lam, M) in enumerate(caches):
            w = 1.0 / (lam + g[t])
            r = yqs[t] - M @ w
            tot += np.mean(r ** 2)
            dpred = -(M @ (w ** 2)) * g[t]                  # d pred / d log gamma
            dl = -2 * np.mean(r * dpred)
            grad += dl * np.array([1.0, logV[t]])
        n = len(caches)
        return tot / n, grad / n
    res = minimize(obj, np.array(x0, float), jac=True, method='L-BFGS-B',
                   bounds=[(-12, 12), (-3, 3)])
    return res.x, res.fun


# ------------------------------------------------------------ spectral KRR
def _post_mean_t(Phi, y, theta_c, gamma):
    """Posterior-mean coefficients (I + Theta G / gamma)^{-1} Theta Phi^T y / gamma.
    Phi: T x n x p, y: T x n, theta_c: p (coordinate variances), gamma: T."""
    G = Phi.transpose(1, 2) @ Phi
    ThG = theta_c[None, :, None] * G / gamma[:, None, None]
    A = torch.eye(G.shape[-1], dtype=G.dtype) + ThG
    rhs = theta_c[None, :] * (Phi.transpose(1, 2) @ y[..., None])[..., 0] / gamma[:, None]
    return torch.linalg.solve(A, rhs[..., None])[..., 0]


def spectral_post_mean(Phi, y, theta, gamma):
    """numpy wrapper; theta per frequency (len K), gamma per task (len T)."""
    th = torch.tensor(np.repeat(theta, 2))
    return _post_mean_t(torch.tensor(Phi), torch.tensor(y), th,
                        torch.tensor(np.broadcast_to(gamma, (Phi.shape[0],)).copy())).numpy()


def fit_spectral_predictive(Phic, yc, Phiq, yq, logV=None, theta0=0.1, maxiter=500):
    """Predictive pretraining of the spectral kernel by the outer query loss.
    Fixed scale gamma = 1 unless logV is given, in which case gamma_t = V_t^{d1}
    (the kernel amplitude absorbs the constant, so d0 is not identifiable)."""
    K = Phic.shape[-1] // 2
    Pc, Pq = torch.tensor(Phic), torch.tensor(Phiq)
    yct, yqt = torch.tensor(yc), torch.tensor(yq)
    lv = torch.tensor(logV) if logV is not None else None

    def obj(par):
        p = torch.tensor(par, requires_grad=True)
        th = p[:K]
        gam = torch.exp(p[K] * lv) if lv is not None else torch.ones(Pc.shape[0], dtype=p.dtype)
        b = _post_mean_t(Pc, yct, th.repeat_interleave(2), gam)
        loss = torch.mean((yqt - (Pq @ b[..., None])[..., 0]) ** 2)
        loss.backward()
        return loss.item(), p.grad.numpy().copy()

    x0 = np.full(K, theta0)
    bnds = [(0.0, 1e3)] * K
    if logV is not None:
        x0 = np.append(x0, 1.0); bnds.append((-3.0, 3.0))
    res = minimize(obj, x0, jac=True, method='L-BFGS-B', bounds=bnds,
                   options=dict(maxiter=maxiter))
    return res.x


def fit_spectral_moments(x, y, K=KMAX):
    """Covariance estimation from off-diagonal products: E[y_i y_j] = k(x_i,x_j), i != j,
    k(x,z) = sum_k b_k 2cos(2 pi k (x-z)).  Non-negative least squares on the pooled
    normal equations; noise variance from the diagonal, sigma^2 = mean y^2 - 2 sum b."""
    k = np.arange(1, K + 1)
    XtX = np.zeros((K, K)); Xty = np.zeros(K); ysq = []
    for xt, yt in zip(x, y):
        iu = np.triu_indices(len(xt), 1)
        d = xt[iu[0]] - xt[iu[1]]
        F = 2 * np.cos(2 * np.pi * np.multiply.outer(d, k))
        r = yt[iu[0]] * yt[iu[1]]
        XtX += F.T @ F; Xty += F.T @ r
        ysq.append(np.mean(yt ** 2))
    R = np.linalg.cholesky(XtX + 1e-10 * np.eye(K))
    b, _ = nnls(R.T, np.linalg.solve(R, Xty))
    s2 = max(np.mean(ysq) - 2 * b.sum(), 1e-3)
    return b, s2
