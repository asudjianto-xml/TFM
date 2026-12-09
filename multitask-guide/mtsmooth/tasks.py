"""Collections of regression tasks.

A task is a dict with context inputs and labels (Xc, yc), query inputs and labels (Xq, yq), and,
for synthetic tasks, the noise-free function values at the query points (fq) and on a grid (fgrid).
"""
import numpy as np

from .kernels import fourier

# --------------------------------------------------------------------------- 1-D band spectrum
BAND = np.array([1.0, 1.0, 0.03, 0.03, 0.3, 0.3])   # variance of each Fourier pair, frequencies 1..6
GRID = np.linspace(0, 1, 256, endpoint=False)


def _basis(x, K):
    x = np.ravel(x)
    cols = []
    for k in range(1, K + 1):
        cols += [np.sqrt(2) * np.cos(2 * np.pi * k * x), np.sqrt(2) * np.sin(2 * np.pi * k * x)]
    return np.stack(cols, -1)


def band_tasks(T, n, m=50, noise_var=1.0, spectrum=BAND, seed=0):
    """T one-dimensional tasks f(x) = sum_k a_k sqrt2 cos(2 pi k x) + b_k sqrt2 sin(2 pi k x).

    noise_var may be a number or a function rng -> variance, for tasks with different noise levels.
    """
    rng = np.random.default_rng(seed)
    K = len(spectrum)
    sd = np.sqrt(np.repeat(spectrum, 2))
    Bg = _basis(GRID, K)
    out = []
    for _ in range(T):
        beta = rng.normal(size=2 * K) * sd
        s2 = noise_var(rng) if callable(noise_var) else noise_var
        xc, xq = rng.uniform(size=n), rng.uniform(size=m)
        fc, fq = _basis(xc, K) @ beta, _basis(xq, K) @ beta
        out.append(dict(Xc=xc[:, None], yc=fc + np.sqrt(s2) * rng.normal(size=n), Xq=xq[:, None], fc=fc,
                        yq=fq + np.sqrt(s2) * rng.normal(size=m), fq=fq, fgrid=Bg @ beta, noise_var=s2))
    return out


def band_oracle_kernel(spectrum=BAND):
    """The true covariance kernel of band_tasks; with penalty = noise variance it gives the Bayes predictor."""
    return lambda A, B: fourier(A, B, spectrum)


# --------------------------------------------------------------------------- multivariate families
FAMILIES = ('linear', 'additive', 'interaction', 'partition')


def _family_function(family, d, rng):
    if family == 'linear':
        w = rng.normal(size=d)
        return lambda X: X @ w
    if family == 'additive':
        fr, ph, a = rng.uniform(0.5, 2.0, d), rng.uniform(0, 2 * np.pi, d), rng.normal(size=d)
        return lambda X: (a * np.sin(fr * X + ph)).sum(1)
    if family == 'interaction':
        pairs = [tuple(rng.choice(d, 2, replace=False)) for _ in range(2)]
        a = rng.normal(size=2)
        return lambda X: sum(a[k] * X[:, i] * X[:, j] for k, (i, j) in enumerate(pairs))
    if family == 'partition':
        feats, cuts = rng.integers(0, d, 7), rng.normal(scale=0.7, size=7)
        leaves = rng.normal(size=8)

        def f(X):
            node = np.zeros(len(X), dtype=int)
            for _ in range(3):
                node = 2 * node + 1 + (X[np.arange(len(X)), feats[node]] > cuts[node])
            return leaves[node - 7]
        return f
    raise ValueError(family)


def family_tasks(T, n=100, m=100, d=4, families=FAMILIES, noise=(0.02, 1.0), seed=0):
    """Tasks from several function families; each function is scaled to unit variance."""
    rng = np.random.default_rng(seed)
    out = []
    for t in range(T):
        fam = families[t % len(families)]
        f = _family_function(fam, d, rng)
        X = rng.uniform(-np.sqrt(3), np.sqrt(3), size=(n + m, d))
        v = f(X)
        v = (v - v.mean()) / (v.std() + 1e-12)
        s2 = np.exp(rng.uniform(np.log(noise[0]), np.log(noise[1])))
        y = v + np.sqrt(s2) * rng.normal(size=n + m)
        out.append(dict(Xc=X[:n], yc=y[:n], Xq=X[n:], yq=y[n:], fq=v[n:], family=fam, noise_var=s2))
    return out


# --------------------------------------------------------------------------- a simple task filter
def snr_filter(tasks, rng=None, max_tries=5, threshold=0.1):
    """Keep a task only if a quick tree model explains part of its variance (out-of-bag R^2 > threshold).

    A simplified version of the learnability filters used by synthetic-data generators such as SDM.
    Returns the boolean mask of accepted tasks.
    """
    from sklearn.ensemble import ExtraTreesRegressor
    keep = []
    for T in tasks:
        X = np.vstack([T['Xc'], T['Xq']]); y = np.concatenate([T['yc'], T['yq']])
        m = ExtraTreesRegressor(n_estimators=25, max_depth=6, bootstrap=True, oob_score=True,
                                random_state=0).fit(X, y)
        keep.append(m.oob_score_ > threshold)
    return np.array(keep)
