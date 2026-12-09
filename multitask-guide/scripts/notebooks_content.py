"""Content of the guide's notebooks: a list of (kind, source) cells per notebook."""

SETUP = r"""import sys, os
try:
    import mtsmooth                                # installed with pip install -e .
except ImportError:                                # otherwise find the folder that holds mtsmooth/
    d = os.path.abspath('')
    while not os.path.isdir(os.path.join(d, 'mtsmooth')) and os.path.dirname(d) != d:
        d = os.path.dirname(d)
    sys.path.insert(0, d)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import mtsmooth as mt
from mtsmooth.tasks import band_tasks, band_oracle_kernel, BAND, GRID
from mtsmooth.plotting import style, save, BLUE, ORANGE, GREEN, YELLOW, GRAY, INK
import warnings; warnings.filterwarnings('ignore', message='IProgress not found')
style()"""

NB = {}

# ============================================================================ 01
NB['01_what_gets_learned'] = [
('md', r"""# 1. What multi-task pretraining learns

A tabular foundation model such as TabPFN or Kumo is trained on many synthetic datasets and then applied to a new dataset without retraining: you give it labeled rows (the *context*) and it predicts new rows (the *query*). This notebook looks at the simplest model that works this way, kernel ridge regression (KRR) with a kernel and a penalty shared by all datasets, so that we can see exactly what training on many datasets produces.

Pretraining produces a **smoother**, a rule for averaging the labels of a new dataset. The kernel says which points should be averaged together and the penalty says how strongly to smooth. Pretraining picks both from the collection of datasets; the new dataset's labels are only averaged, never memorized."""),
('code', SETUP + "\nmt.models.CENTER = False   # these synthetic functions have mean zero"),
('md', r"""## A family of related datasets

Each dataset below has 50 noisy observations of a different function. The functions share a structure. Each is a random mix of the same few frequencies. Frequencies 1–2 carry most of the signal, 5–6 a moderate amount, 3–4 very little, and nothing above 6. You cannot see this from one dataset; you can from many."""),
('code', r"""train = band_tasks(64, n=50, seed=1)
fig, ax = plt.subplots(1, 3, figsize=(10, 2.6), sharey=True)
for a, T in zip(ax, train[:3]):
    a.plot(GRID, T['fgrid'], color=INK, lw=1.5, label='true function')
    a.scatter(T['Xc'][:, 0], T['yc'], s=10, color=BLUE, label='noisy observations')
    a.set_xlabel('x')
ax[0].legend(loc='lower left', fontsize=7)
fig.suptitle('Three of the 64 pretraining datasets', y=1.03)
save(fig, 'nb01_tasks'); plt.show()"""),
('md', r"""## Pretraining two smoothers

* **Pretrained Gaussian kernel**: one bandwidth and one penalty for all datasets, chosen to minimize prediction error on held-out rows of the 64 datasets. This is the most common default smoother.
* **Pretrained spectral kernel**: a weight for each frequency 1–10, estimated from the 64 datasets. Each dataset's frequency content is fitted by least squares; the residuals give the noise level, and the spread of the fitted coefficients across datasets, minus the part due to noise, gives the signal variance at each frequency. This is empirical Bayes."""),
('code', r"""spectral = mt.SpectralKRR(method='moments').fit_tasks(train)
gauss = mt.PretrainedKRR().fit_tasks(train)
print('Gaussian kernel:', gauss.kernel_name_, ' penalty', round(gauss.gamma_, 3))
print('estimated noise variance:', round(spectral.gamma_, 2), '(true value 1.0)')

true = np.r_[BAND, np.zeros(4)]
fig, ax = plt.subplots(figsize=(5.5, 2.6))
k = np.arange(1, 11)
ax.bar(k - 0.2, true, 0.4, color=GRAY, label='true')
ax.bar(k + 0.2, spectral.theta_, 0.4, color=BLUE, label='learned from 64 datasets')
ax.set_xlabel('frequency'); ax.set_ylabel('signal variance'); ax.set_xticks(k); ax.legend()
save(fig, 'nb01_spectrum'); plt.show()"""),
('md', r"""The spectral kernel recovers the structure of the family, including the empty frequencies 7–10 and the near-empty 3–4. The Gaussian kernel cannot represent this. A single bandwidth keeps low frequencies and suppresses high ones, so it must either keep frequencies 3–4 (which carry mostly noise) or lose 5–6 (which carry signal).

## The smoother, seen as weights on the labels

Every prediction of these models is a weighted average of the context labels. The weights are the derivatives of the prediction with respect to each label, which `mt.diagnostics.label_jacobian` computes for any model. Here are the weights each model gives the 50 labels of a *new* dataset when predicting at $x=0.5$."""),
('code', r"""new = band_tasks(1, n=50, seed=99)[0]
models = {'per-dataset tuning (Gaussian)': mt.TunedKRR(), 'pretrained Gaussian': gauss,
          'pretrained spectral': spectral, 'Bayes oracle (true kernel)': mt.FixedKRR(band_oracle_kernel(), 1.0)}
cols = [ORANGE, BLUE, GREEN, INK]
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
o = np.argsort(new['Xc'][:, 0])
for (name, m), c in zip(models.items(), cols):
    w = mt.diagnostics.label_jacobian(m.predict, new['Xc'], new['yc'], np.array([[0.5]]))[0]
    ax[0].plot(new['Xc'][o, 0], w[o], '-o', ms=3, lw=1.2, color=c, label=name)
    ax[1].plot(GRID, m.predict(new['Xc'], new['yc'], GRID[:, None]), color=c, lw=1.5)
ax[1].plot(GRID, new['fgrid'], color=GRAY, lw=1, ls='--', label='true function')
ax[1].scatter(new['Xc'][:, 0], new['yc'], s=8, color=GRAY)
ax[0].axhline(0, color=GRAY, lw=0.6); ax[0].set_xlabel('context input $x_j$'); ax[0].set_ylabel('weight on label $y_j$')
ax[0].set_title('(a) Weights used to predict at x = 0.5'); ax[0].legend(fontsize=7, loc='upper left')
ax[1].set_title('(b) Fits on the new dataset'); ax[1].set_xlabel('x'); ax[1].legend(fontsize=7)
save(fig, 'nb01_weights'); plt.show()

ev = band_tasks(200, n=50, seed=2)
r = {name: mt.evaluate(m, ev, 'fgrid').mean() for name, m in models.items()}
pd.Series({k: v / r['Bayes oracle (true kernel)'] for k, v in r.items()}, name='error / oracle error').round(2)"""),
('md', r"""## Summary

* Pretraining on many datasets chooses a kernel and a penalty, which together set how the labels of a new dataset are averaged. The new dataset enters only through its labels.
* The Gaussian kernel puts a positive bump of weight around the query. The spectral kernel's weights are wavy and partly negative, and they encode which frequencies appear in the pretraining family. These weights let the learned smoother come within 1% of the Bayes oracle here, while the pretrained Gaussian kernel is 87% above it.
* The quality of the result depends on two things: whether the pretraining family resembles your data, and whether the model class can express the right smoother. The next notebooks look at each.""")]

# ============================================================================ 02
NB['02_when_it_helps'] = [
('md', r"""# 2. When multi-task pretraining helps

With a dataset of $n$ rows, one can use a pretrained model or tune a model on the dataset alone. This notebook compares the two as $n$ grows, using

* **per-dataset tuning**: Gaussian-kernel KRR with bandwidth and penalty chosen by leave-one-out error on your data alone;
* **pretrained** spectral KRR learned from $T = 4$, 16 or 64 related datasets;
* the **Bayes oracle**, which knows the true family and noise level, the best any method can do with $n$ rows."""),
('code', SETUP + "\nmt.models.CENTER = False"),
('code', r"""oracle = mt.FixedKRR(band_oracle_kernel(), 1.0)
ns, Ts, rows = [10, 20, 50, 100, 200, 400], [4, 16, 64], []
for n in ns:
    ev = band_tasks(100, n=n, seed=1000 + n)
    rows.append(dict(n=n, method='Bayes oracle', error=mt.evaluate(oracle, ev, 'fgrid').mean()))
    rows.append(dict(n=n, method='tuned on own data', error=mt.evaluate(mt.TunedKRR(), ev, 'fgrid').mean()))
    for T in Ts:
        e = [mt.evaluate(mt.SpectralKRR().fit_tasks(band_tasks(T, n=n, seed=100 * r + T + n)), ev, 'fgrid').mean()
             for r in range(3)]
        rows.append(dict(n=n, method=f'pretrained, T={T}', error=np.mean(e)))
df = pd.DataFrame(rows).pivot(index='n', columns='method', values='error')
ratio = df.div(df['Bayes oracle'], axis=0)
ratio.round(2)"""),
('code', r"""fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
spec = [('tuned on own data', ORANGE, '-'), ('pretrained, T=4', YELLOW, '-'), ('pretrained, T=16', GREEN, '-'),
        ('pretrained, T=64', BLUE, '-'), ('Bayes oracle', INK, '--')]
for name, c, ls in spec:
    ax[0].plot(df.index, df[name], ls, color=c, marker='o', ms=3, label=name)
    ax[1].plot(ratio.index, ratio[name], ls, color=c, marker='o', ms=3)
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel('rows in your dataset, n'); ax[0].set_ylabel('error')
ax[0].set_title('(a) Error'); ax[0].legend(fontsize=7)
ax[1].set_xscale('log'); ax[1].set_xlabel('rows in your dataset, n'); ax[1].set_ylabel('error / oracle error')
ax[1].set_title('(b) Relative to the best possible')
for a in ax:
    a.set_xticks(ns); a.set_xticklabels(ns)
save(fig, 'nb02_curves'); plt.show()"""),
('md', r"""## Summary

* **Pretraining helps most when your dataset is small.** Tuning on your own data is 2.6 to 3.9 times the oracle error at $n \le 50$. The pretrained smoother is within 10% of the oracle at every $n$ even with 4 pretraining datasets, and within 3% with 16 or 64.
* **This needs an efficient estimate of the prior.** Here the prior is estimated directly (empirical Bayes), and each pretraining dataset has 50 more rows than your context. Notebook 3 shows that fitting the smoother to prediction error, as foundation models are trained, needs many more datasets for the same accuracy.
* **The advantage shrinks as $n$ grows.** With hundreds of rows, your own data determines the smoother better, and per-dataset tuning closes part of the gap (panel b). In absolute terms all errors fall (panel a).
* **More pretraining datasets cannot beat the dashed line.** The oracle error is set by the noise and the size of *your* dataset. Pretraining can only close the gap to it.

In practice, a foundation model is most valuable for small and medium tables. For large tables, a well-tuned model on your own data often matches it, unless the pretraining family encodes structure your data cannot reveal.""")]

# ============================================================================ 03
NB['03_how_to_pretrain'] = [
('md', r"""# 3. Fitting the shared smoother

There are two ways to learn the shared kernel from many datasets.

* **Estimate the prior directly** ("moments", empirical Bayes): fit each dataset's frequency coefficients by least squares, estimate the noise level from the residuals, and estimate the signal variance at each frequency from the spread of the coefficients across datasets minus the noise. This needs a model in which signal and noise can be told apart.
* **Fit to prediction error** ("predictive"): split each dataset into context and query rows, and choose the kernel that predicts the query rows best from the context rows. This is how tabular foundation models are trained. It works for any model class and any simulator, without separating signal from noise.

The predictive approach is more general and less efficient, and needs more datasets for the same accuracy. In the theory of the main paper the gap grows with the context size times the signal-to-noise ratio. Meta-learning theory finds the same trade-off between train–validation splits and using all of each task's data (Bai et al., ICML 2021)."""),
('code', SETUP + "\nmt.models.CENTER = False"),
('code', r"""oracle = mt.FixedKRR(band_oracle_kernel(), 1.0)
rows = []
for n in [20, 100]:
    ev = band_tasks(200, n=n, seed=2000 + n)
    r0 = mt.evaluate(oracle, ev, 'fgrid').mean()
    for T in [8, 32, 128]:
        for rep in range(10):
            tr = band_tasks(T, n=n, m=50, seed=1000 * rep + T + n)
            for method in ['moments', 'predictive']:
                m = mt.SpectralKRR(method=method).fit_tasks(tr)
                rows.append(dict(n=n, T=T, rep=rep, method=method, excess=mt.evaluate(m, ev, 'fgrid').mean() / r0 - 1))
runs = pd.DataFrame(rows)
res = runs.groupby(['n', 'T', 'method']).excess.median().unstack()       # median over the 10 replicates
res['ratio'] = res['predictive'] / res['moments']
means = runs.groupby(['n', 'T', 'method']).excess.mean().unstack()
print('median excess error over 10 replicates, and the ratio predictive / moments'); display(res.round(4))
print('means, for comparison'); display(means.round(4))
print('largest predictive excess error:', runs[runs.method == 'predictive'].nlargest(1, 'excess')[['n', 'T', 'rep', 'excess']].to_dict('records'))"""),
('code', r"""fig, ax = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
for a, n in zip(ax, [20, 100]):
    d = res.loc[n]
    a.plot(d.index, d['moments'], '-o', ms=4, color=BLUE, label='estimate prior directly')
    a.plot(d.index, d['predictive'], '-o', ms=4, color=ORANGE, label='fit to prediction error')
    a.set_xscale('log'); a.set_yscale('log'); a.set_xticks([8, 32, 128]); a.set_xticklabels([8, 32, 128])
    a.set_xlabel('number of pretraining datasets, T'); a.set_title(f'context size n = {n}')
ax[0].set_ylabel('median excess error over the oracle'); ax[0].legend(fontsize=7)
save(fig, 'nb03_methods'); plt.show()"""),
('md', r"""## Summary

* Both approaches converge to the oracle as the number of datasets grows. Their median excess error falls roughly in proportion to $1/T$.
* The median excess error of fitting to prediction error is 6.1 to 8.5 times that of the direct estimate at $n=20$ and 6.3 to 11.4 times at $n=100$. Over these two context sizes the ratio is larger at $n=100$ only for $T=128$, so this experiment does not show the growth with context size that the theory predicts.
* The predictive fit occasionally fails badly. At $n=100$ and $T=128$ one replicate has excess error 0.41, which raises the mean of the ten replicates to 0.055 against a median of 0.018; the table and figure therefore use medians.
* If you build your own multi-task model and can estimate the shared prior directly (for example, a covariance pooled across datasets), do so. If you cannot, or the model is a neural network trained on a simulator, budget for many more tasks than a direct estimate would need.""")]

# ============================================================================ 04
NB['04_model_family_limits'] = [
('md', r"""# 4. Limits set by the model class

A pretrained model can only learn the best smoother **within its own class**. Here the class is either a Gaussian kernel (one bandwidth and one penalty) or the spectral kernel (a weight per frequency). If the right smoother is outside the class, more pretraining datasets do not fix it.

For Gaussian *convolution* with one bandwidth (Nadaraya–Watson smoothing on evenly spaced inputs) the theory is classical. Its error falls like $n^{-4/5}$, while the oracle falls like $n^{-1}$ when the functions contain finitely many frequencies, so the ratio grows like $n^{1/5}$. The Gaussian kernel here is KRR with a free penalty, a different family, and that rate result does not apply to it."""),
('code', SETUP + "\nmt.models.CENTER = False"),
('code', r"""oracle = mt.FixedKRR(band_oracle_kernel(), 1.0)
rows = []
for n in [20, 50, 100, 200, 400]:
    ev, tr = band_tasks(100, n=n, seed=3000 + n), band_tasks(64, n=n, seed=4000 + n)
    r0 = mt.evaluate(oracle, ev, 'fgrid').mean()
    rows.append(dict(n=n, T=64, model='Gaussian', ratio=mt.evaluate(mt.PretrainedKRR().fit_tasks(tr), ev, 'fgrid').mean() / r0))
    rows.append(dict(n=n, T=64, model='spectral', ratio=mt.evaluate(mt.SpectralKRR().fit_tasks(tr), ev, 'fgrid').mean() / r0))
ev = band_tasks(100, n=200, seed=5000)
r0 = mt.evaluate(oracle, ev, 'fgrid').mean()
for T in [4, 16, 64, 256]:
    tr = band_tasks(T, n=200, seed=6000 + T)
    rows.append(dict(n=200, T=T, model='Gaussian (vs T)', ratio=mt.evaluate(mt.PretrainedKRR().fit_tasks(tr), ev, 'fgrid').mean() / r0))
    rows.append(dict(n=200, T=T, model='spectral (vs T)', ratio=mt.evaluate(mt.SpectralKRR().fit_tasks(tr), ev, 'fgrid').mean() / r0))
res = pd.DataFrame(rows)
res.pivot_table(index=['n', 'T'], columns='model', values='ratio').round(2)"""),
('code', r"""fig, ax = plt.subplots(1, 2, figsize=(9.5, 3))
a = res[res['T'].eq(64) & res.model.isin(['Gaussian', 'spectral'])]
for name, c in [('Gaussian', ORANGE), ('spectral', BLUE)]:
    d = a[a.model == name]
    ax[0].plot(d.n, d.ratio, '-o', ms=4, color=c, label=f'pretrained {name} kernel')
ax[0].set_xscale('log'); ax[0].set_xticks([20, 50, 100, 200, 400]); ax[0].set_xticklabels([20, 50, 100, 200, 400])
ax[0].set_xlabel('rows per dataset, n'); ax[0].set_ylabel('error / oracle error'); ax[0].legend(fontsize=7)
ax[0].set_title('(a) 64 pretraining datasets')
for name, c in [('Gaussian (vs T)', ORANGE), ('spectral (vs T)', BLUE)]:
    d = res[res.model == name]
    ax[1].plot(d['T'], d.ratio, '-o', ms=4, color=c, label=name.replace(' (vs T)', ' kernel'))
ax[1].set_xscale('log'); ax[1].set_xticks([4, 16, 64, 256]); ax[1].set_xticklabels([4, 16, 64, 256])
ax[1].set_xlabel('number of pretraining datasets, T'); ax[1].set_title('(b) n = 200')
save(fig, 'nb04_limits'); plt.show()"""),
('md', r"""## Summary

* The pretrained Gaussian kernel stays 40% to 100% above the oracle, and adding pretraining datasets (panel b) does not move it. It is 1.50 times the oracle with 4 datasets and with 256. The limit is the model class, not the amount of pretraining.
* Over this range of $n$, with random inputs, its ratio to the oracle falls from 2.0 at $n=20$ to 1.4 at $n=400$. For Gaussian convolution the main paper computes the ratio exactly with evenly spaced inputs, and there it rises from 1.4 at $n=10$ to 3.2 at $n=2560$. The two families behave differently, and for both the cost does not fall with more pretraining datasets.
* With 64 pretraining datasets the spectral kernel stays within 1% of the oracle at every $n$; with 4 it is 8% above at $n=200$.

For tabular foundation models the model class is set by the architecture. A richer class can represent better smoothers, and it also needs more pretraining data, and data closer to the deployment data (notebooks 3 and 5).""")]

# ============================================================================ 05
NB['05_mismatch_and_filtering'] = [
('md', r"""# 5. Mismatch between pretraining and deployment data

Synthetic generators usually **filter** the datasets they produce, for example dropping tasks that a quick tree model cannot learn. NVIDIA's SDM generator, used to train Kumo, does this. Such filters mainly remove noisy datasets. A smoother pretrained on the remaining clean datasets learns a small penalty, which is wrong for noisy real data, so the smoother **undersmooths**.

This notebook reproduces the effect with a simplified filter and shows a cheap remedy, which lets the penalty depend on a noise estimate computed from each dataset."""),
('code', SETUP + "\nmt.models.CENTER = False\nfrom mtsmooth.tasks import snr_filter\nfrom mtsmooth.models import nn_semivariogram"),
('code', r"""noise = lambda rng: np.exp(rng.uniform(np.log(0.1), np.log(50)))   # noise variance differs across datasets
pool = band_tasks(800, n=50, m=50, noise_var=noise, seed=5)
keep = snr_filter(pool)
s2 = np.array([T['noise_var'] for T in pool])
bins = np.exp(np.linspace(np.log(0.1), np.log(50), 9))
mid = np.sqrt(bins[1:] * bins[:-1]); idx = np.digitize(s2, bins) - 1
rej = [1 - keep[idx == b].mean() for b in range(8)]
fig, ax = plt.subplots(figsize=(5, 2.8))
ax.plot(mid, rej, '-o', color=BLUE, ms=4)
ax.set_xscale('log'); ax.set_xlabel('noise variance of the dataset'); ax.set_ylabel('share rejected by the filter')
save(fig, 'nb05_filter'); plt.show()
print('median noise variance: all', round(np.median(s2), 2), ' accepted', round(np.median(s2[keep]), 2))"""),
('code', r"""unfiltered = pool[:128]
filtered = [T for T, k in zip(pool[128:], keep[128:]) if k][:128]
deploy = band_tasks(300, n=50, m=50, noise_var=noise, seed=6)        # your data: not filtered
okern = band_oracle_kernel()
oracle_err = np.array([np.mean((mt.FixedKRR(okern, T['noise_var']).predict(T['Xc'], T['yc'], GRID[:, None]) - T['fgrid']) ** 2)
                       for T in deploy])
dn = np.array([T['noise_var'] for T in deploy]); terc = np.digitize(dn, np.quantile(dn, [1/3, 2/3]))

rows = []
for src, tr in [('unfiltered', unfiltered), ('filtered', filtered)]:
    fixed = mt.PretrainedKRR().fit_tasks(tr)
    adapt = mt.AdaptivePenalty(fixed.kernel_).fit_tasks(tr)
    print(f'{src:10s}: learned penalty {fixed.gamma_:.2f}; adaptive rule log gamma = {adapt.d_[0]:.2f} + {adapt.d_[1]:.2f} log V')
    for name, m in [('one penalty', fixed), ('penalty from noise estimate', adapt)]:
        e = mt.evaluate(m, deploy, 'fgrid')
        rows.append({'pretrained on': src, 'model': name, 'all': e.mean() / oracle_err.mean(),
                     **{lab: e[terc == t].mean() / oracle_err[terc == t].mean() for t, lab in enumerate(['low noise', 'mid noise', 'high noise'])}})
res = pd.DataFrame(rows).set_index(['model', 'pretrained on'])
res.round(2)"""),
('code', r"""fig, ax = plt.subplots(figsize=(7, 3))
groups = ['low noise', 'mid noise', 'high noise', 'all']
bars = [(('one penalty', 'unfiltered'), BLUE, None), (('one penalty', 'filtered'), BLUE, '////'),
        (('penalty from noise estimate', 'unfiltered'), GREEN, None), (('penalty from noise estimate', 'filtered'), GREEN, '////')]
w = 0.2
for i, (key, c, h) in enumerate(bars):
    ax.bar(np.arange(4) + (i - 1.5) * w, res.loc[key, groups], w * 0.9, color=c, hatch=h, edgecolor='white', lw=0,
           label=f'{key[0]}, pretrained {key[1]}')
ax.axhline(1, color=GRAY, lw=0.8, ls='--'); ax.set_xticks(range(4)); ax.set_xticklabels(groups)
ax.set_ylabel('error / oracle error'); ax.legend(fontsize=7, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False); ax.set_ylim(0, None)
save(fig, 'nb05_mismatch'); plt.show()"""),
('md', r"""## Summary

* The filter rejects mostly noisy datasets, so the pretraining collection is cleaner than typical data.
* A single penalty learned on filtered datasets is much smaller and fails on noisy deployment data. A single penalty learned without filtering is a compromise that is poor for clean data. Either way, one fixed penalty cannot suit datasets whose noise levels differ by orders of magnitude.
* Letting the penalty follow a simple noise estimate from each dataset (half the mean squared difference between neighbouring labels) fixes most of this and makes the result much less sensitive to how the pretraining datasets were selected. The learned slope is close to 1, so the penalty scales with the noise variance.

**Practical check.** Before trusting a pretrained model on your data, compare your data's noise level and size with what the model was pretrained on. If your data is noisier, expect undersmoothing, and check out-of-sample error against a well-regularized baseline.""")]

# ============================================================================ 06
NB['06_adapt_and_diagnose'] = [
('md', r"""# 6. Adapting to each dataset and inspecting a model

**Part A.** Real collections of datasets are mixtures. Some relationships are linear, some additive, some involve interactions or thresholds. One pretrained kernel is then a compromise. A simple fix is to fit several candidate kernels to each new dataset and weight them by their leave-one-out error on that dataset, with the penalties and the weighting temperature learned across datasets.

**Part B.** Any model that turns a context into predictions can be probed by moving one label and watching the predictions. This gives the weights the model puts on each label and its effective degrees of freedom, for KRR, for tree ensembles and for a tabular foundation model alike."""),
('code', SETUP + "\nmt.models.CENTER = True\nfrom mtsmooth.kernels import CANDIDATES\nfrom mtsmooth.tasks import family_tasks, FAMILIES"),
('md', "## Part A: a mixture of function families (4 inputs, 25 rows per dataset)"),
('code', r"""train, test = family_tasks(200, n=25, seed=1), family_tasks(200, n=25, seed=2)
models = {'tuned on own data (pick kernel by LOO)': mt.TunedKRR(kernels=CANDIDATES),
          'one pretrained kernel': mt.PretrainedKRR(kernels=CANDIDATES).fit_tasks(train),
          'LOO-weighted kernels, pretrained': mt.LOOAggregate(CANDIDATES).fit_tasks(train)}
by_family = {f: mt.PretrainedKRR(kernels=CANDIDATES).fit_tasks([T for T in train if T['family'] == f]) for f in FAMILIES}
fam = np.array([T['family'] for T in test])
err = {name: mt.evaluate(m, test, 'fq') for name, m in models.items()}
err['told the family (benchmark)'] = np.array([np.mean((by_family[T['family']].predict(T['Xc'], T['yc'], T['Xq']) - T['fq']) ** 2) for T in test])
tab = pd.DataFrame({name: {**{f: e[fam == f].mean() for f in FAMILIES}, 'all': e.mean()} for name, e in err.items()}).T
print('chosen single kernel:', models['one pretrained kernel'].kernel_name_)
tab.round(3)"""),
('code', r"""agg = models['LOO-weighted kernels, pretrained']
W = pd.DataFrame([agg.weights(T['Xc'], T['yc']) for T in test]); W['family'] = fam
print('average weight given to each candidate kernel, by family of the dataset')
W.groupby('family').mean().loc[list(FAMILIES)].round(2)"""),
('code', r"""fig, ax = plt.subplots(figsize=(8, 3))
names, cols = list(tab.index), [ORANGE, GRAY, GREEN, BLUE]
w = 0.2
for i, (nm, c) in enumerate(zip(names, cols)):
    ax.bar(np.arange(5) + (i - 1.5) * w, tab.loc[nm], w * 0.9, color=c, label=nm)
ax.set_xticks(range(5)); ax.set_xticklabels(list(tab.columns)); ax.set_ylabel('error (function variance 1)')
ax.legend(fontsize=7); save(fig, 'nb06_families'); plt.show()"""),
('md', r"""With 25 rows, choosing a kernel by leave-one-out on each dataset alone is unreliable, and one pretrained kernel is a compromise that suits no family well. Weighting the candidates by their leave-one-out error on each dataset, with penalties and the weighting temperature learned across datasets, does better than both and closes part of the gap to being told the family. The weights it chooses shift with the family.

(With 100 rows per dataset, which you can try by changing `n`, leave-one-out on each dataset alone has error 0.160, the same as being told the family, and the LOO-weighted pretrained kernels have 0.166. The dataset then carries enough information to choose its own kernel.)

## Part B: probing any model by moving its labels

`label_jacobian` moves each context label slightly and records how the predictions change. For KRR with a fixed kernel and penalty these are exactly the smoother's weights. `effective_dof` adds up how much each fitted value follows its own label: about 1 for a constant fit and about $n$ for interpolation. We use a one-dimensional dataset so the weights can be plotted."""),
('code', r"""from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
mt.models.CENTER = False
T = band_tasks(1, n=60, noise_var=0.5, seed=11)[0]
pre = mt.PretrainedKRR().fit_tasks(band_tasks(64, n=60, noise_var=0.5, seed=12))
predictors = {'KRR, pretrained': pre.predict, 'KRR, tuned on own data': mt.TunedKRR().predict,
              '10 nearest neighbours': mt.SklearnInContext(KNeighborsRegressor(10)).predict,
              'random forest': mt.SklearnInContext(RandomForestRegressor(100, min_samples_leaf=3, random_state=0)).predict,
              'gradient boosting': mt.SklearnInContext(GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=0)).predict}
kumo = mt.tfm.kumo_predictor() if os.environ.get('USE_KUMO', '1') == '1' else None
if kumo is not None:
    predictors['Kumo Tabular (foundation model)'] = kumo
else:
    print('Kumo not available; skipping it.')"""),
('code', r"""rng = np.random.default_rng(0)
xq = np.array([[0.5]])
rows, weights = [], {}
for name, p in predictors.items():
    J = mt.diagnostics.label_jacobian(p, T['Xc'], T['yc'], xq)
    weights[name] = J[0]
    rows.append(dict(model=name, dof=mt.diagnostics.effective_dof(p, T['Xc'], T['yc']),
                     negative_share=mt.diagnostics.negative_share(J),
                     jacobian_change=mt.diagnostics.jacobian_change(p, T['Xc'], T['fc'], np.linspace(0.05, 0.95, 10)[:, None], np.sqrt(0.5), rng)))
diag = pd.DataFrame(rows).set_index('model')
diag.round(2)"""),
('code', r"""o = np.argsort(T['Xc'][:, 0])
k = len(weights); ncol = 3; nrow = int(np.ceil(k / ncol))
fig, ax = plt.subplots(nrow, ncol, figsize=(10, 2.4 * nrow), sharex=True)
for a, (name, w) in zip(ax.ravel(), weights.items()):
    a.vlines(T['Xc'][o, 0], 0, w[o], color=BLUE, lw=2)
    a.axhline(0, color=GRAY, lw=0.6); a.axvline(0.5, color=GRAY, lw=0.6, ls=':')
    a.set_title(f"{name}\ndof {diag.loc[name, 'dof']:.1f}", fontsize=8)
for a in ax.ravel()[k:]:
    a.axis('off')
fig.supxlabel('context input $x_j$ (prediction at x = 0.5)', fontsize=9)
save(fig, 'nb06_weights'); plt.show()"""),
('md', r"""For tree ensembles a small change in one label can move a split, so their finite-difference weights include contributions from labels far from the query. Read them as sensitivities of the prediction, not as a fixed averaging kernel.

## Summary

* When datasets come from different kinds of relationships, weighting candidate kernels by their leave-one-out error on each dataset had error 0.410 with 25 rows, against 0.461 for one pretrained kernel and 0.366 when told the family.
* Any in-context predictor can be inspected by moving its labels. The label weights show where a prediction gets its information, and the degrees of freedom show how closely it follows the labels.
* **Adaptive models have changing weights.** For a fixed smoother (pretrained KRR, nearest neighbours) the weights do not depend on the labels, so the "Jacobian change" between two noise draws is zero. Models that adapt to the data (tuning on the dataset, trees, foundation models) have weights that move with the noise.""")]

# ============================================================================ 07
NB['07_case_study_credit'] = [
('md', r"""# 7. Case study: synthetic pretraining for credit portfolios

Can a smoother pretrained only on synthetic tables help on real data? This notebook pretrains Gaussian-kernel KRR (one length scale and one ridge value) on synthetic credit tables and applies it, without change, to five public credit portfolios from OpenML. It is the experiment of Chapter 6 of the book, with the same code and random streams, plus gradient boosting and Kumo.

The **credit prior** draws one to four correlated latent risk factors per table, makes each column a noisy reading of one factor in the form of a score, an amount, a count, a ratio or a flag, and draws defaults from log-odds built from the factors, with a default rate between 1% and 50% and missing values that become more likely as risk rises. A **generic prior** with independent Gaussian columns, a random smooth log-odds and balanced classes serves as a control.

Each portfolio gives 100 tasks of $n$ context loans and 250 test loans. Inputs are standardized on the context and divided by the square root of the number of columns. KRR is fitted to the 0/1 default labels, so its pretraining objective is the Brier score. The methods are

* KRR with the length scale and ridge **tuned on each context** by leave-one-out error;
* KRR with settings **pretrained** on 128 tasks from the credit prior, from the generic prior, from the other four portfolios, or from the other half of the same portfolio (which uses data of the target);
* logistic regression with its penalty pretrained on the credit prior, and gradient boosting fitted to each context;
* Kumo Tabular, if available.

Ranking is measured by the Gini coefficient, $2\,\mathrm{AUC}-1$, and calibration by the Brier score. The portfolios are downloaded on first use, and the run takes about 15 minutes."""),
('code', SETUP + r"""
from mtsmooth import credit as cr
from sklearn.ensemble import GradientBoostingClassifier
data = cr.credit_portfolios()
for name, (X, y) in data.items():
    print(f'{name}: {len(y)} loans, {X.shape[1]} columns, default rate {y.mean():.3f}')
rng = np.random.default_rng(1)
tabs = [cr.credit_prior_table(rng, 2000) for _ in range(1000)]
rates = np.array([t[1].mean() for t in tabs])
print(f'credit prior, 1000 tables: median {np.median([t[0].shape[1] for t in tabs]):.0f} columns, default rate median '
      f'{np.median(rates):.3f}, 10% to 90% {np.quantile(rates, 0.1):.3f} to {np.quantile(rates, 0.9):.3f}')"""),
('code', r"""def boosting(Xc, yc, Xq):
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=0)
    return gb.fit(Xc, yc).predict_proba(Xq)[:, 1]

extra = {'gradient boosting on the context': boosting}
kumo = mt.tfm.kumo_predictor() if os.environ.get('USE_KUMO', '1') == '1' else None
if kumo is not None:
    extra['Kumo Tabular'] = kumo
else:
    print('Kumo not available; skipping it.')
res = cr.credit_run(data, extra=extra)
methods = [c for c in res.columns if c not in ('n', 'portfolio', 'settings', 'C') and not c.endswith(' brier')]
for src in ['credit prior', 'generic prior', 'other portfolios', 'same portfolio']:
    print(f'KRR pretrained on {src} (length scale, ridge):',
          {n: sorted({tuple(np.round(s[src], 2)) for s in g.settings}) for n, g in res.groupby('n')})
print('logistic regression: C =', res.C.iloc[0])
gini = pd.DataFrame({m: res.groupby('n')[m].apply(lambda s: np.mean([e.mean() for e in s])) for m in methods}).T
brier = pd.DataFrame({m: res.groupby('n')[m + ' brier'].apply(lambda s: np.mean([e.mean() for e in s])) for m in methods}).T
print('mean Gini coefficient over the five portfolios'); display(gini.round(3))
print('mean Brier score over the five portfolios'); display(brier.round(4))"""),
('code', r"""pairs = [('KRR pretrained, credit prior', 'KRR tuned on the context'),
         ('KRR pretrained, credit prior', 'KRR pretrained, generic prior'),
         ('KRR pretrained, generic prior', 'KRR tuned on the context'),
         ('KRR pretrained, credit prior', 'KRR pretrained, same portfolio'),
         ('KRR pretrained, credit prior', 'logistic regression, C pretrained on the credit prior'),
         ('KRR pretrained, credit prior', 'gradient boosting on the context')]
if 'Kumo Tabular' in methods:
    pairs.append(('KRR pretrained, credit prior', 'Kumo Tabular'))
for a, b in pairs:
    print(f'Gini, {a} minus {b} (per portfolio, paired over 100 tasks)')
    display(cr.paired(res, a, b).round(4))
    print(f'Brier, {a} minus {b}')
    display(cr.paired(res, a, b, ' brier').round(4))"""),
('code', r"""ns = sorted(res.n.unique())
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
spec = [('KRR tuned on the context', ORANGE, '--'), ('gradient boosting on the context', YELLOW, '--'),
        ('KRR pretrained, generic prior', GRAY, '-'), ('KRR pretrained, same portfolio', GREEN, '-'),
        ('logistic regression, C pretrained on the credit prior', INK, ':'), ('Kumo Tabular', INK, '-'),
        ('KRR pretrained, credit prior', BLUE, '--')]                 # drawn last: it nearly coincides with same portfolio
for name, c, ls in spec:
    if name in gini.index:
        ax[0].plot(ns, gini.loc[name, ns], ls, color=c, marker='o', ms=3, label=name)
ax[0].set_xscale('log'); ax[0].set_xticks(ns, minor=False); ax[0].set_xticks([], minor=True); ax[0].set_xticklabels(ns)
ax[0].set_xlabel('context loans, n'); ax[0].set_ylabel('mean Gini coefficient'); ax[0].set_title('(a) Five portfolios')
d = cr.paired(res, 'KRR pretrained, credit prior', 'KRR pretrained, generic prior')
for name, c, mk in zip(cr.PORTFOLIOS, [BLUE, ORANGE, GREEN, YELLOW, GRAY], 'osd^v'):
    ax[1].plot(ns, d[name], '-', color=c, marker=mk, ms=4, lw=1, label=name)
ax[1].axhline(0, color=INK, lw=0.8); ax[1].set_xscale('log'); ax[1].set_xticks(ns); ax[1].set_xticks([], minor=True); ax[1].set_xticklabels(ns)
ax[1].set_xlabel('context loans, n'); ax[1].set_ylabel('difference in Gini'); ax[1].set_title('(b) Credit prior minus generic prior')
ax[0].legend(fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False)
ax[1].legend(fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False)
save(fig, 'nb07_credit'); plt.show()"""),
('md', r"""## Summary

* KRR with settings pretrained only on the synthetic credit prior beats the same model tuned on each context, by 0.045, 0.042 and 0.025 in Gini coefficient at 50, 100 and 200 loans, with a lower Brier score, in all five portfolios at each size.
* The credit structure of the prior matters. A generic synthetic prior does not improve consistently on tuning each context, and the credit prior beats it in all five portfolios at each size. Settings pretrained on other loans of the same portfolio, which use data of the target, are within 0.001 in Gini coefficient of the credit prior on average.
* Logistic regression with a penalty pretrained on the credit prior is slightly below the KRR. Gradient boosting fitted to each context is the least accurate model at 50 loans.
* Kumo, used on the 0/1 labels as a regression model, has the highest Gini coefficient at every size, and its lead over the KRR grows with the number of loans. The KRR is higher on the vehicle loans.
* German credit has only 1000 loans, so its evaluation tasks overlap heavily, and its standard errors understate the uncertainty.""")]
