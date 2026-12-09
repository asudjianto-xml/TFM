"""Experiment A (task count x context size on an equispaced grid) and
Experiment D (exact Gaussian-filter restriction cost in the sequence model)."""
import itertools, json, sys
import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else 'results'
rng = np.random.default_rng(20261209)
b = np.array([1.0, 0.03, 0.3]); q = 4; p = 12
NS = [32, 64, 128, 256]; TS = [4, 16, 64, 256, 1024]; REPS = 400


def risk(g, v):  # integrated risk for group gains g
    return float(np.sum(q * ((1 - g) ** 2 * b + g ** 2 * v)))


def c_const(v):
    m = b + v
    return dict(M1=float(np.sum(2 * v ** 2 / m)),
                M1q=float(np.sum(2 * v ** 2 / m * (1 + q / p - q * v / (p * m)))),
                M2=float(np.sum(v * (2 * b + v) / m)))


def draw(T, n):
    v = 1 / n
    beta = rng.normal(size=(T, p)) * np.sqrt(np.repeat(b, q))
    zc = beta + rng.normal(size=(T, p)) * np.sqrt(v)
    zq = beta + rng.normal(size=(T, p)) * np.sqrt(v)
    return beta, zc, zq


grp = lambda a: a.reshape(a.shape[0], 3, q)
rows = []
for n in NS:
    v = 1 / n; Rstar = risk(b / (b + v), v); c = c_const(v)
    # M0: exact context-only LOO over a gain grid (independent of T)
    grid = [0, .1, .25, .5, .75, .9, .97, .995, 1]
    Gg = np.array(list(itertools.product(grid, repeat=3)))
    N0 = 20000
    beta, zc, _ = draw(N0, n)
    rest = rng.chisquare(n - p, N0)            # residual noise energy outside the span
    Z = grp(zc ** 2).sum(2)
    num = rest[:, None] + n * ((1 - Gg[None]) ** 2 * Z[:, None]).sum(2)
    loo = num / n / (1 - q * Gg.sum(1) / n)[None] ** 2
    gj = np.repeat(Gg[loo.argmin(1)], q, axis=1)
    e0 = ((gj * zc - beta) ** 2).sum(1)
    rows.append(dict(n=n, T=0, method='M0', risk=e0.mean(), se=e0.std() / np.sqrt(N0),
                     oracle=Rstar))
    for T in TS:
        acc = {k: [] for k in ['M1', 'M1q', 'M2']}
        for _ in range(REPS):
            _, zc, zq = draw(T, n)
            mC = grp(zc ** 2).mean((0, 2))
            g1 = np.clip(1 - v / mC, 0, 1)
            vhat = np.mean((zc - zq) ** 2) / 2
            g1q = np.clip(1 - vhat / mC, 0, 1)
            g2 = np.clip(grp(zc * zq).sum((0, 2)) / grp(zc ** 2).sum((0, 2)), 0, 1)
            for k, g in [('M1', g1), ('M1q', g1q), ('M2', g2)]:
                acc[k].append(risk(g, v))
        for k, a in acc.items():
            a = np.array(a)
            rows.append(dict(n=n, T=T, method=k, risk=a.mean(), se=a.std() / np.sqrt(REPS),
                             oracle=Rstar, c_theory=c[k], pred=Rstar + c[k] / T))
dfA = pd.DataFrame(rows)
dfA['ratio'] = dfA.risk / dfA.oracle
dfA['T_excess'] = (dfA.risk - dfA.oracle) * dfA['T']
dfA.to_csv(f'{OUT}/expA_sequence.csv', index=False)

# ------------------------------------------------------------- Experiment D
# Sequence model: frequency k >= 1 has two real coordinates.
# Functions are centred with known zero mean, so the constant mode is excluded
# from every filter (oracle and Gaussian alike); frequencies k = 1..4000.
kk = np.arange(1, 4001)
bk = np.zeros(4000); bk[:6] = [1, 1, .03, .03, .3, .3]
mult = np.full(4000, 2)
om = 2 * np.pi * kk


def seqrisk(g, v):
    return float(np.sum(mult * ((1 - g) ** 2 * bk + g ** 2 * v)))


def pava_decreasing(y, w):
    """Weighted isotonic regression, non-increasing."""
    blocks = []
    for yi, wi in zip(y, w):
        blocks.append([yi * wi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]:
            s, ww, c = blocks.pop(); blocks[-1][0] += s; blocks[-1][1] += ww; blocks[-1][2] += c
    out = []
    for s, ww, c in blocks:
        out += [s / ww] * c
    return np.array(out)


rowsD = []
for n in [10, 40, 160, 640, 2560]:
    v = 1 / n
    gs = bk / (bk + v); Ro = seqrisk(gs, v)
    hs = np.geomspace(1e-4, 1, 4000)
    Rh = np.array([seqrisk(np.exp(-h ** 2 * om ** 2 / 2), v) for h in hs])
    i = Rh.argmin()
    gmono = pava_decreasing(gs, mult * (bk + v))
    rowsD.append(dict(n=n, v=v, oracle=Ro, gauss=Rh[i], h_opt=hs[i],
                      gauss_excess=Rh[i] - Ro, mono=seqrisk(gmono, v),
                      mono_excess=seqrisk(gmono, v) - Ro, gauss_ratio=Rh[i] / Ro))
dfD = pd.DataFrame(rowsD)
dfD.to_csv(f'{OUT}/expD_restriction.csv', index=False)
pd.set_option('display.width', 200)
print(dfA.to_string()); print(dfD.to_string())
