"""Sample regression tasks from the SDM prior (commit 3141ce9) with or without the
loader's ExtraTrees filter.  Mirrors train/kumo/tabular/loader.py::_sample_dataset
for regression with the Small stage-1 recipe flags (y-heavy-tail 0 so the robust
probe is off, keep-trivial 0, min-regression-train-std 0.1, relabel/coarsen/
high-cardinality/near-empty/latent-driver/softmax-argmax probabilities 0).
Deviations: fixed row count and context fraction, and a column cap (see NCOL)."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'ext', 'sdm'))
from sdm import Task, Stype
from sdm.prior import UniformInt
from sdm.prior.filter import should_drop
from sdm.prior.tabular.transform._table import category_values, categorical_mask, feature_order
from train.kumo.tabular.prior import make_prior

NCOL = (2, 30)


def make():
    return make_prior(Task.regression, y_heavy_tail_prob=0.0, relabel_prob=0.0, coarsen_prob=0.0,
                      high_cardinality_prob=0.0, near_empty_missingness_prob=0.0,
                      latent_driver_missingness_prob=0.0, softmax_argmax_prob=0.0)


def sample_task(prior, num_rows, train_size, generator, use_filter=True, ncol=NCOL):
    num_columns = UniformInt(ncol[0], ncol[1]).sample(generator=generator)
    for attempt in range(100):
        schema = prior.schema_sampler.sample(num_columns=num_columns, num_classes=None,
                                             generator=generator)
        sample = prior.sample(num_rows=num_rows, schema=schema, generator=generator)
        if sample is None:
            continue
        x, y = sample
        features = torch.cat((x.numerical, category_values(x.categorical, x.numerical.dtype)),
                             dim=-1)[..., feature_order(x)]
        cat = categorical_mask(x)
        target = y.numerical.squeeze(-1)
        if target.std(correction=0) < 1e-8 or target[:train_size].std(correction=0) <= 0.1:
            continue
        keep = (features[:train_size] != features[:1]).any(dim=0)
        keep &= ~features[:train_size].isnan().all(dim=0)
        features, cat = features[:, keep], cat[keep]
        if features.size(-1) == 0:
            continue
        if use_filter and attempt < 5 and should_drop(x=features, y=target, task_type=Task.regression,
                                                      drop_trivial=True, drop_unlearnable=True):
            continue
        return features.double().numpy(), target.double().numpy(), cat.numpy(), attempt
    raise RuntimeError('no task')


def standardize(X, y, n):
    """Loader-style context standardization of features and target, plus missing indicators."""
    Xc = np.where(np.isfinite(X[:n]), X[:n], np.nan)
    mu = np.nan_to_num(np.nanmean(Xc, 0)); sd = np.sqrt(np.nan_to_num(np.nanvar(Xc, 0))) + 1e-6
    Z = np.clip((X - mu) / sd, -100, 100)
    miss = ~np.isfinite(Z)
    Z = np.where(miss, 0.0, Z)
    cols = miss[:n].any(0)
    if cols.any():
        Z = np.concatenate([Z, miss[:, cols].astype(float)], 1)
    ym, ys = y[:n].mean(), y[:n].std()
    return Z, (y - ym) / ys


def sample_many(k, seed, num_rows=256, train_size=128, use_filter=True):
    prior = make()
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    out = []
    while len(out) < k:
        try:
            X, y, cat, att = sample_task(prior, num_rows, train_size, g, use_filter)
        except Exception:
            continue
        Z, ys = standardize(X, y, train_size)
        out.append(dict(X=Z, y=ys, raw_X=X, raw_y=y, cat=cat, attempts=att, d=X.shape[1]))
    return out


if __name__ == '__main__':
    import time
    t = time.time(); a = sample_many(20, 1, use_filter=True); print('filtered', time.time() - t)
    t = time.time(); b = sample_many(20, 1, use_filter=False); print('unfiltered', time.time() - t)
    print([x['d'] for x in a], [x['attempts'] for x in a])
