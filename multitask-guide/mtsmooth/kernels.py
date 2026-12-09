"""Kernels used in the guide.  All functions take arrays of shape (n, d) or (n,) and return Gram matrices."""
import numpy as np


def _2d(X):
    X = np.asarray(X, dtype=float)
    return X[:, None] if X.ndim == 1 else X


def sqdist(X1, X2):
    X1, X2 = _2d(X1), _2d(X2)
    return ((X1[:, None, :] - X2[None, :, :]) ** 2).sum(-1)


def rbf(X1, X2, lengthscale=0.1):
    """Gaussian kernel exp(-|x-x'|^2 / (2 l^2))."""
    return np.exp(-sqdist(X1, X2) / (2 * lengthscale ** 2))


def linear(X1, X2):
    X1, X2 = _2d(X1), _2d(X2)
    return X1 @ X2.T / X1.shape[1]


def additive(X1, X2, lengthscale=0.7):
    """Average of one-dimensional Gaussian kernels: suits sums of one-variable effects."""
    X1, X2 = _2d(X1), _2d(X2)
    return np.mean([rbf(X1[:, j], X2[:, j], lengthscale) for j in range(X1.shape[1])], axis=0)


def interaction(X1, X2, lengthscale=1.0):
    """Average over pairs of products of one-dimensional Gaussian kernels: suits pairwise interactions."""
    X1, X2 = _2d(X1), _2d(X2)
    d = X1.shape[1]
    U = [rbf(X1[:, j], X2[:, j], lengthscale) for j in range(d)]
    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    return np.mean([U[i] * U[j] for i, j in pairs], axis=0)


def fourier(X1, X2, weights):
    """Stationary periodic kernel sum_k w_k 2 cos(2 pi k (x - x')) on [0, 1]."""
    D = np.subtract.outer(np.ravel(X1), np.ravel(X2))
    return sum(w * 2 * np.cos(2 * np.pi * (k + 1) * D) for k, w in enumerate(weights))


CANDIDATES = {
    'linear': linear,
    'additive': additive,
    'interaction': interaction,
    'rbf': lambda A, B: rbf(A, B, 0.7 * np.sqrt(_2d(A).shape[1])),
}
