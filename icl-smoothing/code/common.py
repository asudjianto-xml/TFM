"""Shared pieces for the attention-as-smoother experiments.

Task priors (Gaussian processes through random Fourier features, optionally with jumps),
the attention heads, pretraining, and evaluation on fixed functions.  Everything runs on
CPU in float64.
"""
import math

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

SIG = 1 / 3          # noise standard deviation
N = 100              # context size
M = 64               # query points per training task
NF = 200             # random Fourier features
RK = 1 / (2 * math.sqrt(math.pi))   # R(K) for the Gaussian kernel
GRID = torch.linspace(0, 1, 400)
PRETRAIN_SEED = 0
EVAL_SEED = 19001
LAGS = (1, 2, 4, 8, 16)
PAL = dict(blue='#257de0', orange='#f47230', green='#00b894', yellow='#f2a600', gray='#6b7280', ink='#1f2937')


# ----------------------------------------------------------------------------- priors
def ell_fixed(ell):
    return lambda B, g: torch.full((B,), float(ell))


def ell_loguniform(lo=0.03, hi=0.3):
    return lambda B, g: torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * torch.rand(B, generator=g))


def sample_fun(B, ell_fn, g, p_jump=0.0):
    ell = ell_fn(B, g)
    P = dict(w=torch.randn(B, NF, generator=g) / ell[:, None],
             b=2 * math.pi * torch.rand(B, NF, generator=g),
             a=torch.randn(B, NF, generator=g), ell=ell)
    if p_jump > 0:
        has = torch.rand(B, generator=g) < p_jump
        K = torch.randint(1, 4, (B,), generator=g)
        P['loc'] = torch.rand(B, 3, generator=g)
        P['size'] = 1.5 * torch.randn(B, 3, generator=g) * ((torch.arange(3)[None] < K[:, None]) & has[:, None])
    return P


def f_eval(P, x):
    """Evaluate a batch of functions at x of shape (B, k)."""
    v = (P['a'][:, None, :] * torch.cos(x[..., None] * P['w'][:, None, :] + P['b'][:, None, :])).sum(-1) * math.sqrt(2 / NF)
    if 'loc' in P:
        v = v + ((x[..., None] > P['loc'][:, None, :]).double() * P['size'][:, None, :]).sum(-1)
    return v


def sample_tasks(B, ell_fn, g, p_jump=0.0, nq=M):
    P = sample_fun(B, ell_fn, g, p_jump)
    xc = torch.sort(torch.rand(B, N, generator=g), -1).values
    xq = torch.rand(B, nq, generator=g)
    fc, fq = f_eval(P, xc), f_eval(P, xq)
    return dict(xc=xc, yc=fc + SIG * torch.randn(B, N, generator=g), xq=xq, fq=fq,
                yq=fq + SIG * torch.randn(B, nq, generator=g), ell=P['ell'])


# ----------------------------------------------------------------------------- test functions
def _doppler(x):
    return torch.sqrt(x * (1 - x)) * torch.sin(2.1 * math.pi / (x + 0.05))


_fine = torch.linspace(0, 1, 100001)
_DSD = _doppler(_fine).std().item()
FUNS = {
    'sine': lambda x: math.sqrt(2) * torch.sin(2 * math.pi * x),
    'step': lambda x: 2.0 * (x > 0.5).double(),
    'Doppler': lambda x: _doppler(x) / _DSD,
    'constant': lambda x: torch.zeros_like(x),
}


def eval_design():
    g = torch.Generator().manual_seed(EVAL_SEED)
    return torch.sort(torch.rand(N, generator=g)).values


# ----------------------------------------------------------------------------- heads
def _attend(s, yc):
    a = torch.softmax(s, -1)
    return (a @ yc[..., None])[..., 0], a


def nw(xc, yc, xq, h, return_weights=False):
    h = torch.as_tensor(h)
    if h.dim() == 1:
        h = h[:, None, None]
    out, a = _attend(-(xq[..., :, None] - xc[..., None, :]) ** 2 / (2 * h ** 2), yc)
    return (out, a) if return_weights else out


def dot_head(xc, yc, xq, omega, c):
    return _attend(c ** 2 * torch.cos(omega * (xq[..., :, None] - xc[..., None, :])), yc)[0]


def raw_dot(xc, yc, xq, a, b):
    return _attend((a * xq + b)[..., :, None] * xc[..., None, :], yc)[0]


def variograms(xc, yc):
    """Half mean squared differences of labels at lags in LAGS (inputs sorted)."""
    return torch.stack([0.5 * ((yc[..., k:] - yc[..., :-k]) ** 2).mean(-1) for k in LAGS], -1)


def vario_h(theta, xc, yc):
    return torch.exp((theta[0] + (torch.log(variograms(xc, yc)) * theta[1:]).sum(-1)).clamp(-7, 0))


def vario_head(xc, yc, xq, theta):
    return nw(xc, yc, xq, vario_h(theta, xc, yc))


def bilateral(xc, yc, xq, h1, h, tau, keys='raw', return_parts=False):
    m = nw(xc, yc, xq, h1)                          # pilot at the query
    kv = yc if keys == 'raw' else nw(xc, yc, xc, h1)
    s = -(xq[..., :, None] - xc[..., None, :]) ** 2 / (2 * h ** 2) - (m[..., :, None] - kv[..., None, :]) ** 2 / (2 * tau ** 2)
    out, a = _attend(s, yc)
    return (out, a, m) if return_parts else out


# parameterized wrappers: theta is an unconstrained tensor
HEADS = {
    'fixed': (lambda th, xc, yc, xq: nw(xc, yc, xq, torch.exp(th[0])), [math.log(0.1)]),
    'dot': (lambda th, xc, yc, xq: dot_head(xc, yc, xq, torch.exp(th[0]), torch.exp(th[1])), [0.0, 1.0]),
    'raw': (lambda th, xc, yc, xq: raw_dot(xc, yc, xq, th[0], th[1]), [1.0, 0.0]),
    'vario': (lambda th, xc, yc, xq: vario_head(xc, yc, xq, th), [math.log(0.02)] + [0.0] * len(LAGS)),
    'bilateral': (lambda th, xc, yc, xq: bilateral(xc, yc, xq, *torch.exp(th)), [math.log(0.02), math.log(0.02), 0.0]),
    'bilateral-smooth': (lambda th, xc, yc, xq: bilateral(xc, yc, xq, *torch.exp(th), keys='smooth'),
                         [math.log(0.02), math.log(0.02), 0.0]),
}


def pretrain(name, ell_fn, steps, p_jump=0.0, B=64, lr=0.03, seed=PRETRAIN_SEED, init=None):
    fn, th0 = HEADS[name]
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    th = torch.tensor(th0 if init is None else init, requires_grad=True)
    opt = torch.optim.Adam([th], lr=lr)
    for _ in range(steps):
        T = sample_tasks(B, ell_fn, g, p_jump)
        loss = ((fn(th, T['xc'], T['yc'], T['xq']) - T['yq']) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return th.detach()


def apply(name, th, xc, yc, xq):
    with torch.no_grad():
        return HEADS[name][0](th, xc, yc, xq)


def task_error(name, th, T, chunk=250):
    """Mean squared error against the latent function at the query points."""
    errs = []
    for i in range(0, len(T['xc']), chunk):
        p = apply(name, th, T['xc'][i:i + chunk], T['yc'][i:i + chunk], T['xq'][i:i + chunk])
        errs.append(((p - T['fq'][i:i + chunk]) ** 2).mean(-1))
    return torch.cat(errs)


def noise_draws(R, seed=EVAL_SEED):
    g = torch.Generator().manual_seed(seed + 1)
    return SIG * torch.randn(R, N, generator=g)


def bias_var(name, th, fun, X=None, R=200):
    """Integrated squared bias and variance on GRID over R noise draws for a fixed design."""
    X = eval_design() if X is None else X
    Y = fun(X)[None] + noise_draws(R)
    P = apply(name, th, X.expand(R, N), Y, GRID.expand(R, len(GRID)))
    b2 = ((P.mean(0) - fun(GRID)) ** 2).mean().item()
    v = P.var(0).mean().item()
    return b2, v, b2 + v, P


def jac(name, th, X, y, xq):
    f = lambda yy: HEADS[name][0](th, X[None], yy[None], xq[None])[0]
    return torch.func.jacrev(f)(y)


def dof(name, th, fun, R=20, X=None):
    X = eval_design() if X is None else X
    Y = fun(X)[None] + noise_draws(R)
    return float(np.mean([torch.trace(jac(name, th, X, Y[r], X)).item() for r in range(R)]))


def neg_share(name, th, fun, R=20, X=None, nq=100):
    X = eval_design() if X is None else X
    xq = torch.linspace(0, 1, nq)
    Y = fun(X)[None] + noise_draws(R)
    neg = tot = 0.0
    for r in range(R):
        J = jac(name, th, X, Y[r], xq)
        neg += J.clamp(max=0).abs().sum().item()
        tot += J.abs().sum().item()
    return neg / tot


def closed_form_h(kappa, n=N, sig=SIG):
    return (sig ** 2 * RK / (n * kappa)) ** 0.2


def roughness(fun):
    x = torch.linspace(0, 1, 200001)
    d2 = torch.diff(fun(x), 2) / (x[1] - x[0]) ** 2
    return (d2 ** 2).mean().item()


def mismatch_ratio(r):
    return (r ** 4 + 4 / r) / 5
