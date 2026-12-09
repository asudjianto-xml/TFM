"""Synthetic pretraining for real credit portfolios.

The experiment of Chapter 6 of the book (Sudjianto, Tabular foundation models from first principles):
kernel ridge regression with one Gaussian length scale and one ridge value, pretrained on synthetic credit
tables and applied unchanged to five public credit portfolios from OpenML.  The functions and random
streams are those of the book's code/ch06_multitask.py, so the numbers agree with the chapter; gradient
boosting and Kumo are added here and draw no random numbers, so they leave the other results unchanged.
"""
import numpy as np
import pandas as pd

PORTFOLIOS = {"Give Me Some Credit": 46929, "Taiwan credit card": 42477, "FICO HELOC": 46932,
              "German credit": 31, "Vehicle loan": 46430}                  # OpenML ids
ELLS = np.geomspace(0.1, 10, 13)                                           # length scales on normalized inputs
LAMS = np.geomspace(1e-2, 1e3, 21)                                         # ridge values
LOGIT_CS = np.geomspace(1e-3, 1e2, 11)                                     # inverse penalties of logistic regression


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ------------------------------------------------------------------ kernel ridge regression on many tasks
def rbf(a, c, ell):
    """Gaussian kernel between the rows of a (T, n, d) and c (T, m, d)."""
    d2 = (a ** 2).sum(-1)[:, :, None] + (c ** 2).sum(-1)[:, None, :] - 2 * a @ c.transpose(0, 2, 1)
    return np.exp(-0.5 * np.clip(d2, 0, None) / ell ** 2)


def grid_errors(xc, yc, xq, yq, ells, lams, loo=False):
    """Mean squared error at xq of KRR for every length scale and ridge value, shape (T, L, G);
    with loo=True the exact leave-one-out errors on the context as well."""
    shape = (xc.shape[0], len(ells), len(lams))
    err = np.empty(shape)
    lo = np.empty(shape) if loo else None
    for a, ell in enumerate(ells):
        mu, U = np.linalg.eigh(rbf(xc, xc, ell))
        mu = np.clip(mu, 0, None)
        inv = 1.0 / (mu[:, None, :] + lams[None, :, None])
        coef = np.einsum("tni,tn->ti", U, yc)[:, None, :] * inv
        err[:, a] = ((np.einsum("tmi,tli->tlm", rbf(xq, xc, ell) @ U, coef) - yq[:, None]) ** 2).mean(-1)
        if loo:
            lo[:, a] = ((np.einsum("tni,tli->tln", U, coef) / np.einsum("tni,tli->tln", U ** 2, inv)) ** 2).mean(-1)
    return (err, lo) if loo else err


def pretrain_length_scale(x, y, n_context, ells, lams):
    """The length scale and ridge value with the smallest query error averaged over the tasks."""
    xc, yc = x[:, :n_context], y[:, :n_context]
    xq, yq = x[:, n_context:], y[:, n_context:]
    err = grid_errors(xc, yc, xq, yq, ells, lams).mean(0)
    a, b = np.unravel_index(err.argmin(), err.shape)
    return ells[a], lams[b]


def krr_rbf(xc, yc, xq, ell, lam):
    K = rbf(xc, xc, ell) + lam * np.eye(xc.shape[1])
    return np.einsum("tmn,tn->tm", rbf(xq, xc, ell), np.linalg.solve(K, yc[..., None])[..., 0])


def fit_centered(xc, yc, xq, ell, lam):
    """KRR on the context with the context default rate removed and added back."""
    mu = yc.mean(1, keepdims=True)
    return mu + krr_rbf(xc, yc - mu, xq, ell, lam)


def pretrain_on(tasks, n, ells=ELLS, lams=LAMS):
    a, b, c, e = tasks
    mu = b.mean(1, keepdims=True)
    return pretrain_length_scale(np.concatenate([a, c], 1), np.concatenate([b - mu, e - mu], 1), n, ells, lams)


# ------------------------------------------------------------------ synthetic priors
def credit_prior_table(rng, N):
    """A synthetic credit table of N loans (Listing 6.3 of the book).

    The columns read correlated latent risk factors, and the labels follow log-odds built from the same
    factors."""
    K, d = rng.integers(1, 5), rng.integers(5, 31)
    rho = rng.uniform(0, 0.6)               # correlation between the risk factors
    C = rho + (1 - rho) * np.eye(K)
    F = rng.normal(size=(N, K)) @ np.linalg.cholesky(C).T
    # each column reads one factor with noise, or is pure noise, and becomes a credit field
    load = rng.uniform(0.5, 0.98, d)
    factor = rng.integers(0, K, d)
    Z = F[:, factor] * load + rng.normal(size=(N, d)) * np.sqrt(1 - load ** 2)
    pure = rng.random(d) < 0.15
    Z[:, pure] = rng.normal(size=(N, pure.sum()))
    field = [lambda z: np.round(650 + 60 * z),              # bureau-style score
             lambda z: np.exp(rng.uniform(0.5, 1.5) * z),   # skewed amount
             lambda z: rng.poisson(np.exp(0.7 * z - 0.5)),  # count
             lambda z: sigmoid(1.5 * z),                    # ratio
             lambda z: (z > rng.uniform(0, 1.5)) * 1.0]     # flag
    kinds = rng.integers(0, 5, d)
    X = np.column_stack([field[k](Z[:, j]) for j, k in enumerate(kinds)]).astype(float)
    # log-odds: a monotone or U-shaped term for each factor, the product of two terms and a factor that
    # no column reads
    shape = rng.integers(0, 3, K)
    g = np.where(shape == 0, F, np.where(shape == 1, np.logaddexp(0, 2 * F), F ** 2 - 1))
    g = g * rng.choice([-1, 1], K) * rng.uniform(0.5, 1.5, K)
    main = g.sum(1)
    pair = g[:, 0] * g[:, -1] if K > 1 else np.zeros(N)
    share_pair = rng.uniform(0, 0.3)
    unread, share_unread = rng.normal(size=N), rng.uniform(0, 0.3)
    eta = main
    for term, share in [(pair, share_pair), (unread, share_unread)]:
        if term.std() > 0:
            eta = eta + term / term.std() * np.sqrt(share) * main.std()
    eta = (eta - eta.mean()) / eta.std() * rng.uniform(1, 3)
    # intercept, by bisection, for a default rate drawn between 1% and 50%
    rate = np.exp(rng.uniform(np.log(0.01), np.log(0.5)))
    lo, hi = -20.0, 20.0
    for _ in range(50):
        b = 0.5 * (lo + hi)
        lo, hi = (b, hi) if sigmoid(eta + b).mean() < rate else (lo, b)
    risk = eta + b
    y = (rng.random(N) < sigmoid(risk)) * 1.0
    # in about a fifth of the columns, missing values whose rate rises with the risk
    for j in np.flatnonzero(rng.random(d) < 0.2):
        u = rng.random(N)
        p = sigmoid(rng.uniform(-3, -1) + rng.uniform(0, 1) * risk)
        X[u < p, j] = np.nan
    return X, y


def generic_prior_table(rng, N):
    """A synthetic table with no credit structure: independent Gaussian columns, log-odds a random linear
    term plus a random smooth term, scaled to a standard deviation between 1 and 3, balanced classes."""
    d = rng.integers(5, 31)
    X = rng.normal(size=(N, d))
    W = rng.normal(size=(d, 20)) / np.sqrt(d)
    eta = X @ rng.normal(size=d) / np.sqrt(d) + np.cos(X @ W * 2 + rng.uniform(0, 2 * np.pi, 20)) @ rng.normal(size=20)
    eta = (eta - eta.mean()) / eta.std() * rng.uniform(1, 3)
    return X, (rng.random(N) < sigmoid(eta)) * 1.0


# ------------------------------------------------------------------ real portfolios and tasks
def months(text):
    """'1yrs 11mon' -> 23."""
    parts = text.str.extract(r"(\d+)yrs (\d+)mon").astype(float)
    return 12 * parts[0] + parts[1]


def credit_portfolios():
    """Numeric columns (missing values as NaN) and default indicators of the five portfolios.

    Text columns become integer codes ordered by frequency; identifiers and dates are dropped, and the
    vehicle-loan dates of birth become ages at disbursal.  Downloaded from OpenML on first use."""
    from sklearn.datasets import fetch_openml
    out = {}
    for name, did in PORTFOLIOS.items():
        b = fetch_openml(data_id=did, as_frame=True, parser="auto")
        X, t = b.data.copy(), b.target.astype(str)
        y = t.isin(["Yes", "1", "Bad", "bad"]).to_numpy().astype(float)
        if name == "Vehicle loan":
            birth = pd.to_datetime(X["date.of.birth"], format="%d-%m-%y")
            birth = birth.where(birth.dt.year <= 2000, birth - pd.DateOffset(years=100))
            X["age"] = (pd.to_datetime(X["disbursaldate"], format="%d-%m-%y") - birth).dt.days / 365.25
            X["average.acct.age"], X["credit.history.length"] = months(X["average.acct.age"]), months(X["credit.history.length"])
            X = X.drop(columns=["uniqueid", "branch_id", "supplier_id", "manufacturer_id", "current_pincode_id", "state_id",
                                "employee_code_id", "mobileno_avl_flag", "date.of.birth", "disbursaldate"])
        for c in X.columns:
            if not pd.api.types.is_numeric_dtype(X[c]):
                order = X[c].value_counts().index
                X[c] = X[c].map({v: i for i, v in enumerate(order)}).astype(float)
        out[name] = (X.to_numpy(float), y)
    return out


def prepare(A, labels, n):
    """Standardize a table with the statistics of its first n (context) rows, fill missing values with
    the context mean, clip at four standard deviations and divide by the square root of the number of
    columns, so that one length scale applies to tables of any width."""
    with np.errstate(all="ignore"):
        mu = np.nanmean(A[:n], 0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    A = np.where(np.isnan(A), mu, A)
    sd = A[:n].std(0)
    keep = sd > 0
    A = np.clip((A[:, keep] - mu[keep]) / sd[keep], -4, 4) / np.sqrt(max(keep.sum(), 1))
    return A[:n], labels[:n], A[n:], labels[n:]


def both_classes(labels, n):
    return 0 < labels[:n].sum() < n and 0 < labels[n:].sum() < len(labels) - n


def stack_tasks(tasks, n, m):
    """Pad tasks of different widths with zero columns, which do not change distances."""
    d = max(t[0].shape[1] for t in tasks)
    xc, xq = np.zeros((len(tasks), n, d)), np.zeros((len(tasks), m, d))
    for i, t in enumerate(tasks):
        xc[i, :, :t[0].shape[1]], xq[i, :, :t[2].shape[1]] = t[0], t[2]
    return xc, np.stack([t[1] for t in tasks]), xq, np.stack([t[3] for t in tasks])


def portfolio_tasks(rng, X, y, rows, T, n, m, subset_columns):
    """T tasks of n context and m test loans drawn from the given rows of one portfolio."""
    d, tasks = X.shape[1], []
    while len(tasks) < T:
        idx = rng.choice(rows, n + m, replace=False)
        if not both_classes(y[idx], n):
            continue
        cols = rng.choice(d, rng.integers(min(5, d), d + 1), replace=False) if subset_columns else np.arange(d)
        tasks.append(prepare(X[np.ix_(idx, cols)], y[idx], n))
    return stack_tasks(tasks, n, m)


def prior_tasks(rng, T, n, m, table=None):
    """T tasks of n context and m test loans, each from a new synthetic table."""
    table = table or credit_prior_table
    tasks = []
    while len(tasks) < T:
        X, y = table(rng, n + m)
        if both_classes(y, n):
            tasks.append(prepare(X, y, n))
    return stack_tasks(tasks, n, m)


# ------------------------------------------------------------------ other models and the experiment
def fit_logit(xc, yc, xq, C):
    from sklearn.linear_model import LogisticRegression
    return np.stack([LogisticRegression(C=C, max_iter=2000).fit(xc[t], yc[t]).predict_proba(xq[t])[:, 1]
                     for t in range(len(xc))])


def pretrain_logit(tasks):
    """The inverse penalty of logistic regression with the smallest mean Brier score on the test loans."""
    xc, yc, xq, yq = tasks
    return LOGIT_CS[np.argmin([((fit_logit(xc, yc, xq, C) - yq) ** 2).mean() for C in LOGIT_CS])]


def per_task(predict, xc, yc, xq):
    """Apply predict(Xc, yc, Xq) to each task, without the zero columns that pad it."""
    out = []
    for t in range(len(xc)):
        used = np.abs(xc[t]).sum(0) > 0
        out.append(predict(xc[t][:, used], yc[t], xq[t][:, used]))
    return np.stack(out)


def gini(y, score):
    from sklearn.metrics import roc_auc_score
    return 2 * roc_auc_score(y, score) - 1


def credit_run(data, n_values=(50, 100, 200), T=128, m=250, n_eval=100, extra=None, ells=ELLS, lams=LAMS):
    """Gini coefficient and Brier score of each method on n_eval tasks of each portfolio.

    Each portfolio's loans are split in half: evaluation tasks come from one half, and pretraining tasks
    from a synthetic prior, from the other four portfolios or from the other half.  extra maps names to
    functions predict(Xc, yc, Xq) applied to each context, such as gradient boosting or Kumo."""
    out, names = [], list(data)
    for n in n_values:
        credit_tasks = prior_tasks(np.random.default_rng([n, 99]), T, n, m)
        credit_setting = pretrain_on(credit_tasks, n, ells, lams)
        generic = pretrain_on(prior_tasks(np.random.default_rng([n, 98]), T, n, m, generic_prior_table), n, ells, lams)
        C = pretrain_logit(credit_tasks)
        for p, name in enumerate(names):
            rng = np.random.default_rng([n, p])
            X, y = data[name]
            rows = rng.permutation(len(y))
            pool_pt, pool_ev = rows[: len(y) // 2], rows[len(y) // 2:]
            xc, yc, xq, yq = portfolio_tasks(rng, X, y, pool_ev, n_eval, n, m, subset_columns=False)
            others = [q for q in names if q != name]
            settings = {
                "generic prior": generic,
                "credit prior": credit_setting,
                "other portfolios": pretrain_on(stack_tasks([task for q in others for task in zip(*portfolio_tasks(
                    rng, *data[q], np.arange(len(data[q][1])), T // len(others), n, m, subset_columns=True))], n, m),
                    n, ells, lams),
                "same portfolio": pretrain_on(portfolio_tasks(rng, X, y, pool_pt, T, n, m, subset_columns=False),
                                              n, ells, lams)}
            _, lo = grid_errors(xc, yc - yc.mean(1, keepdims=True), xq, yq, ells, lams, loo=True)
            ia, ib = np.unravel_index(lo.reshape(n_eval, -1).argmin(1), lo.shape[1:])
            score = {"KRR tuned on the context": np.concatenate(
                [fit_centered(xc[t:t + 1], yc[t:t + 1], xq[t:t + 1], ells[ia[t]], lams[ib[t]]) for t in range(n_eval)])}
            for label, (ell, lam) in settings.items():
                score[f"KRR pretrained, {label}"] = fit_centered(xc, yc, xq, ell, lam)
            score["logistic regression, C pretrained on the credit prior"] = fit_logit(xc, yc, xq, C)
            for label, predict in (extra or {}).items():
                score[label] = per_task(predict, xc, yc, xq)
            row = dict(n=n, portfolio=name, settings=settings, C=C)
            for k, sc in score.items():
                row[k] = np.array([gini(yq[t], sc[t]) for t in range(n_eval)])
                row[k + " brier"] = ((np.clip(sc, 0, 1) - yq) ** 2).mean(1)
            out.append(row)
    return pd.DataFrame(out)


def paired(res, a, b, measure=""):
    """Mean difference a - b by context size over portfolios, with the per-portfolio differences (paired
    over tasks), their standard errors and the number of portfolios where a is higher."""
    rows = []
    for n, g in res.groupby("n"):
        d = [(ea - eb) for ea, eb in zip(g[a + measure], g[b + measure])]
        means = np.array([x.mean() for x in d])
        rows.append(dict(n=n, mean=means.mean(), **{p: x for p, x in zip(g.portfolio, means)},
                         max_se=max(x.std(ddof=1) / np.sqrt(len(x)) for x in d), higher=f"{(means > 0).sum()}/{len(means)}"))
    return pd.DataFrame(rows).set_index("n")
