"""Model-agnostic diagnostics: how much do predictions move when a label moves?

They need only predict(Xc, yc, Xq), so they apply to KRR, to scikit-learn models refitted on each
context, and to tabular foundation models such as TabPFN or Kumo.
"""
import numpy as np


def label_jacobian(predict, Xc, yc, Xq, eps=None):
    """J[q, j] = d prediction(Xq[q]) / d yc[j], by central finite differences.

    For a linear smoother, row q is the set of weights the model gives the context labels.  Tree models
    respond in steps, so eps should not be tiny; the default is 5% of the label standard deviation.
    """
    eps = 0.05 * yc.std() if eps is None else eps
    J = np.empty((len(Xq), len(yc)))
    for j in range(len(yc)):
        up, dn = yc.copy(), yc.copy()
        up[j] += eps; dn[j] -= eps
        J[:, j] = (predict(Xc, up, Xq) - predict(Xc, dn, Xq)) / (2 * eps)
    return J


def effective_dof(predict, Xc, yc, eps=None):
    """Effective degrees of freedom: the sum over context points of d fitted value / d own label.

    About 1 for a constant fit, about n for interpolation.  For Gaussian noise its expectation equals the
    covariance-penalty definition of Stein and Efron.
    """
    eps = 0.05 * yc.std() if eps is None else eps
    tot = 0.0
    for j in range(len(yc)):
        up, dn = yc.copy(), yc.copy()
        up[j] += eps; dn[j] -= eps
        tot += (predict(Xc, up, Xc[j:j + 1])[0] - predict(Xc, dn, Xc[j:j + 1])[0]) / (2 * eps)
    return tot


def negative_share(J):
    """Fraction of total absolute label sensitivity that is negative."""
    return np.clip(J, None, 0).__abs__().sum() / (np.abs(J).sum() + 1e-300)


def jacobian_change(predict, Xc, f_c, Xq, noise_sd, rng, eps=None):
    """Relative change of the label Jacobian between two noise draws: 0 for any fixed linear smoother."""
    y1 = f_c + noise_sd * rng.normal(size=len(f_c))
    y2 = f_c + noise_sd * rng.normal(size=len(f_c))
    J1, J2 = label_jacobian(predict, Xc, y1, Xq, eps), label_jacobian(predict, Xc, y2, Xq, eps)
    return np.linalg.norm(J1 - J2) / (np.linalg.norm(J1) + 1e-300)
