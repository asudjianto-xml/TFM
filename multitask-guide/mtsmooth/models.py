"""In-context predictors built from kernel ridge regression (KRR).

Every model has predict(Xc, yc, Xq): it takes a labeled context and returns predictions at the query
inputs, as a tabular foundation model does.  Pretrained models also have fit_tasks(tasks), which learns
shared settings from many tasks.  Context labels are centred at their mean before smoothing unless models.CENTER is False.
"""
import numpy as np
from scipy.optimize import minimize, nnls

from .kernels import rbf, fourier

LENGTHSCALES = np.exp(np.linspace(np.log(0.01), np.log(3.0), 14))
PENALTIES = np.exp(np.linspace(np.log(1e-3), np.log(1e3), 25))


# --------------------------------------------------------------------------- building blocks
def _eig(K):
    lam, U = np.linalg.eigh(K)
    return np.clip(lam, 0, None), U


DEVICE = None   # torch device for the predictive fit; None picks the GPU when available
CENTER = True   # centre context labels at their mean before smoothing (set False for mean-zero synthetic tasks)


def krr(Kcc, Kqc, y, gamma):
    """KRR prediction at the query points (labels centred at their mean when CENTER is True)."""
    mu = y.mean() if CENTER else 0.0
    a = np.linalg.solve(Kcc + gamma * np.eye(len(y)), y - mu)
    return mu + Kqc @ a


def loo_mse(lam, U, y, gammas):
    """Exact leave-one-out mean squared error of KRR for each penalty, from one eigendecomposition."""
    yc = y - (y.mean() if CENTER else 0.0)
    z = U.T @ yc
    out = []
    for g in np.atleast_1d(gammas):
        w = 1 / (lam + g)
        resid = U @ (w * z)
        diag = (U ** 2) @ w
        out.append(np.mean((resid / diag) ** 2))
    return np.array(out)


def _pred_all_gammas(lam, U, Kqc, y, gammas):
    """Query predictions for every penalty in gammas, shape (len(gammas), n_query)."""
    mu = y.mean() if CENTER else 0.0
    z = U.T @ (y - mu)
    B = Kqc @ U
    return mu + (B[None] * (z / (lam[None] + gammas[:, None]))[:, None, :]).sum(-1)


def nn_semivariogram(X, y):
    """Half the mean squared difference between each label and the label of its nearest neighbour."""
    D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    j = D.argmin(1)
    return 0.5 * np.mean((y - y[j]) ** 2)


# --------------------------------------------------------------------------- fixed and per-dataset models
class FixedKRR:
    """KRR with a given kernel and penalty, e.g. the Bayes predictor when both are known."""

    def __init__(self, kernel, gamma):
        self.kernel, self.gamma = kernel, gamma

    def predict(self, Xc, yc, Xq):
        g = self.gamma(Xc, yc) if callable(self.gamma) else self.gamma
        return krr(self.kernel(Xc, Xc), self.kernel(Xq, Xc), yc, g)


class TunedKRR:
    """No pretraining: choose kernel and penalty on each dataset by exact leave-one-out error.

    kernels: dict name -> kernel function.  Default: Gaussian kernels over a grid of lengthscales.
    """

    def __init__(self, kernels=None, gammas=PENALTIES):
        self.kernels = kernels or {f'rbf{l:.3g}': (lambda A, B, l=l: rbf(A, B, l)) for l in LENGTHSCALES}
        self.gammas = gammas
        self.last_choice = None

    def predict(self, Xc, yc, Xq):
        best = (np.inf, None, None)
        for name, k in self.kernels.items():
            lam, U = _eig(k(Xc, Xc))
            e = loo_mse(lam, U, yc, self.gammas)
            i = int(e.argmin())
            if e[i] < best[0]:
                best = (e[i], name, self.gammas[i])
        self.last_choice = best[1:]
        k = self.kernels[best[1]]
        return krr(k(Xc, Xc), k(Xq, Xc), yc, best[2])


# --------------------------------------------------------------------------- pretrained models
def _task_loss_grid(kernel, tasks, gammas, target='yq'):
    """Mean query error over tasks for each penalty, for one fixed kernel."""
    tot = np.zeros(len(gammas))
    for T in tasks:
        lam, U = _eig(kernel(T['Xc'], T['Xc']))
        P = _pred_all_gammas(lam, U, kernel(T['Xq'], T['Xc']), T['yc'], gammas)
        tot += ((P - T[target][None]) ** 2).mean(1)
    return tot / len(tasks)


class PretrainedKRR:
    """One kernel and one penalty shared by all datasets, chosen to minimize query error across tasks.

    kernels: dict name -> kernel function (the candidates).  Default: Gaussian kernels over a lengthscale
    grid, so pretraining learns a single bandwidth and penalty.
    """

    def __init__(self, kernels=None, gammas=PENALTIES):
        self.kernels = kernels or {f'rbf{l:.3g}': (lambda A, B, l=l: rbf(A, B, l)) for l in LENGTHSCALES}
        self.gammas = gammas

    def fit_tasks(self, tasks):
        best = (np.inf, None, None)
        self.loss_ = {}
        for name, k in self.kernels.items():
            L = _task_loss_grid(k, tasks, self.gammas)
            self.loss_[name] = L
            i = int(L.argmin())
            if L[i] < best[0]:
                best = (L[i], name, self.gammas[i])
        self.kernel_name_, self.gamma_ = best[1], best[2]
        self.kernel_ = self.kernels[best[1]]
        return self

    def predict(self, Xc, yc, Xq):
        return krr(self.kernel_(Xc, Xc), self.kernel_(Xq, Xc), yc, self.gamma_)


class SpectralKRR:
    """One-dimensional periodic kernel sum_k theta_k 2cos(2 pi k (x-x')) with weights learned across tasks.

    method='moments': estimate the prior directly (empirical Bayes). Each pretraining task's Fourier
        coefficients are fitted by least squares on all its rows; the noise variance comes from the
        residuals, and the signal variance per frequency from the coefficients' mean square minus noise.
    method='predictive': minimize query error across tasks, as a tabular foundation model is trained.
    """

    def __init__(self, n_freq=10, method='moments'):
        self.n_freq, self.method = n_freq, method

    def fit_tasks(self, tasks):
        if self.method == 'moments':
            # empirical Bayes: least-squares Fourier coefficients of each task (all its rows); their mean
            # square across tasks minus the part due to noise estimates the signal variance per frequency
            K = self.n_freq
            m2, var, s2 = [], [], []
            for T in tasks:
                x = np.ravel(np.concatenate([T['Xc'], T['Xq']])) if 'yq' in T else np.ravel(T['Xc'])
                y = np.concatenate([T['yc'], T['yq']]) if 'yq' in T else T['yc']
                y = y - (y.mean() if CENTER else 0.0)
                a = 2 * np.pi * np.outer(x, np.arange(1, K + 1))
                B = np.sqrt(2) * np.hstack([np.cos(a), np.sin(a)])
                G = np.linalg.pinv(B.T @ B)
                c = G @ B.T @ y
                r = y - B @ c
                m2.append(c ** 2); var.append(np.diag(G)); s2.append(r @ r / max(len(y) - 2 * K, 1))
            self.gamma_ = max(float(np.mean(s2)), 1e-3)
            th = np.mean(m2, 0) - self.gamma_ * np.mean(var, 0)
            self.theta_ = np.maximum((th[:K] + th[K:]) / 2, 0.0)   # cosine and sine share one variance
        else:
            import torch
            dev = torch.device(DEVICE or ('cuda' if torch.cuda.is_available() else 'cpu'))
            f64 = dict(dtype=torch.float64, device=dev)
            # all tasks are solved in one batched call; tasks of different sizes are grouped by size
            groups = {}
            for T in tasks:
                groups.setdefault((len(T['yc']), len(T['yq'])), []).append(T)
            B = [tuple(torch.tensor(np.stack([np.ravel(T[k]) for T in G]), **f64) for k in ('Xc', 'yc', 'Xq', 'yq'))
                 for G in groups.values()]
            ks = torch.arange(1, self.n_freq + 1, **f64)
            p = torch.zeros(self.n_freq, requires_grad=True, **f64)
            opt = torch.optim.LBFGS([p], max_iter=200, line_search_fn='strong_wolfe')

            def closure():
                opt.zero_grad()
                # weights far above the noise level give no shrinkage and a flat loss; cap them so the fit stays finite
                th = torch.exp(p.clamp(max=np.log(1e4)))
                loss = 0
                for xc, yc, xq, yq in B:               # xc: (tasks, n), xq: (tasks, m)
                    Kcc = (th * 2 * torch.cos(2 * np.pi * ks * (xc[:, :, None, None] - xc[:, None, :, None]))).sum(-1)
                    Kqc = (th * 2 * torch.cos(2 * np.pi * ks * (xq[:, :, None, None] - xc[:, None, :, None]))).sum(-1)
                    mu = yc.mean(1, keepdim=True) if CENTER else torch.zeros_like(yc[:, :1])
                    a = torch.linalg.solve(Kcc + torch.eye(xc.shape[1], **f64), (yc - mu)[..., None])[..., 0]
                    loss = loss + (((mu + (Kqc @ a[..., None])[..., 0] - yq) ** 2).mean(1)).sum()
                loss = loss / len(tasks)
                loss.backward()
                return loss
            opt.step(closure)
            self.theta_, self.gamma_ = np.exp(p.detach().cpu().clamp(max=np.log(1e4)).numpy()), 1.0
        return self

    def kernel(self, A, B):
        return fourier(A, B, self.theta_)

    def predict(self, Xc, yc, Xq):
        return krr(self.kernel(Xc, Xc), self.kernel(Xq, Xc), yc, self.gamma_)


class AdaptivePenalty:
    """A pretrained kernel whose penalty depends on the dataset: log gamma = d0 + d1 log V(D).

    V(D) is the nearest-neighbour semivariogram of the context labels, a rough noise estimate.  The kernel
    comes from a fitted model with a kernel attribute (or a kernel function); d0 and d1 are learned by
    minimizing query error across tasks.
    """

    def __init__(self, kernel):
        self.kernel = kernel

    def _gamma(self, Xc, yc, d):
        return np.exp(d[0] + d[1] * np.log(nn_semivariogram(Xc, yc) + 1e-12))

    def fit_tasks(self, tasks):
        cache = []
        for T in tasks:
            lam, U = _eig(self.kernel(T['Xc'], T['Xc']))
            cache.append((lam, U, self.kernel(T['Xq'], T['Xc']), T, np.log(nn_semivariogram(T['Xc'], T['yc']) + 1e-12)))

        def loss(d):
            tot = 0
            for lam, U, Kqc, T, lv in cache:
                g = np.array([np.exp(np.clip(d[0] + d[1] * lv, -12, 12))])
                tot += np.mean((_pred_all_gammas(lam, U, Kqc, T['yc'], g)[0] - T['yq']) ** 2)
            return tot / len(cache)
        self.d_ = minimize(loss, x0=[0.0, 1.0], method='Nelder-Mead').x
        return self

    def predict(self, Xc, yc, Xq):
        return krr(self.kernel(Xc, Xc), self.kernel(Xq, Xc), yc, self._gamma(Xc, yc, self.d_))


class LOOAggregate:
    """Combine KRR fits from several candidate kernels with weights exp(-LOO error / temperature).

    Each candidate's penalty and the temperature are learned across tasks; the weights are computed
    afresh on every dataset from its own leave-one-out errors.
    """

    def __init__(self, kernels, gammas=PENALTIES, temperatures=np.exp(np.linspace(np.log(0.003), np.log(1.0), 15))):
        self.kernels, self.gammas, self.temperatures = kernels, gammas, temperatures

    def _parts(self, Xc, yc, Xq):
        preds, errs = [], []
        v = yc.var() + 1e-12
        for name, k in self.kernels.items():
            Kcc = k(Xc, Xc)
            lam, U = _eig(Kcc)
            errs.append(loo_mse(lam, U, yc, [self.gamma_[name]])[0] / v)
            preds.append(krr(Kcc, k(Xq, Xc), yc, self.gamma_[name]))
        return np.array(preds), np.array(errs)

    def fit_tasks(self, tasks):
        self.gamma_ = {}
        for name, k in self.kernels.items():
            self.gamma_[name] = self.gammas[int(_task_loss_grid(k, tasks, self.gammas).argmin())]
        parts = [self._parts(T['Xc'], T['yc'], T['Xq']) + (T['yq'],) for T in tasks]
        loss = []
        for th in self.temperatures:
            tot = 0
            for P, e, yq in parts:
                w = np.exp(-(e - e.min()) / th); w /= w.sum()
                tot += np.mean((w @ P - yq) ** 2)
            loss.append(tot / len(parts))
        self.temperature_ = self.temperatures[int(np.argmin(loss))]
        return self

    def weights(self, Xc, yc):
        _, e = self._parts(Xc, yc, Xc[:1])
        w = np.exp(-(e - e.min()) / self.temperature_)
        return dict(zip(self.kernels, w / w.sum()))

    def predict(self, Xc, yc, Xq):
        P, e = self._parts(Xc, yc, Xq)
        w = np.exp(-(e - e.min()) / self.temperature_)
        return (w / w.sum()) @ P


class Standardized:
    """Standardize the context labels (mean 0, variance 1) before predicting and undo it afterwards,
    as tabular foundation models do.  fit_tasks standardizes the training tasks the same way."""

    def __init__(self, model):
        self.model = model

    @staticmethod
    def _std(T):
        mu, sd = T['yc'].mean(), T['yc'].std() + 1e-12
        out = dict(T, yc=(T['yc'] - mu) / sd, yq=(T['yq'] - mu) / sd)
        return out

    def fit_tasks(self, tasks):
        self.model.fit_tasks([self._std(T) for T in tasks])
        return self

    def predict(self, Xc, yc, Xq):
        mu, sd = yc.mean(), yc.std() + 1e-12
        return mu + sd * self.model.predict(Xc, (yc - mu) / sd, Xq)


class SklearnInContext:
    """Wrap a scikit-learn regressor so that it fits on the context and predicts the query."""

    def __init__(self, estimator):
        self.estimator = estimator

    def predict(self, Xc, yc, Xq):
        from sklearn.base import clone
        return clone(self.estimator).fit(Xc, yc).predict(Xq)


# --------------------------------------------------------------------------- evaluation
def evaluate(model, tasks, target='fq'):
    """Mean squared error per task.  target='fq' (latent function at the query points), 'fgrid' (latent
    function on the 1-D grid) or 'yq' (noisy query labels)."""
    from .tasks import GRID
    out = []
    for T in tasks:
        Xq = GRID[:, None] if target == 'fgrid' else T['Xq']
        out.append(np.mean((model.predict(T['Xc'], T['yc'], Xq) - T[target]) ** 2))
    return np.array(out)
