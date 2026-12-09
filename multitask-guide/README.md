# Multi-Task Pretraining as Learning a Smoother: A Practical Guide

Agus Sudjianto and Denis Burakov (2026). SSRN working paper 7805403, <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7805403>.
The guide is also in [`guide/guide.pdf`](guide/guide.pdf).

## The paper

Tabular foundation models such as TabPFN, TabICL and Kumo Tabular are pretrained on many synthetic datasets and
then predict on a new dataset from its labeled rows alone, without further training. The guide explains what such
pretraining produces and when to rely on it, using kernel ridge regression (KRR) as a model in which every step can
be computed and inspected.

KRR predicts at a new input by a weighted sum of the context labels, with weights set by a kernel and a penalty.
When the kernel and the penalty are shared by many datasets and chosen on them, pretraining estimates the
covariance of the functions behind the datasets and their noise level, which is empirical Bayes, and in-context
prediction applies the resulting smoother to the labels of a new dataset. The guide states the results of two
working papers without proofs and illustrates each with a notebook:

1. **What pretraining produces.** A smoother whose label weights encode the prior of the pretraining population.
2. **When it helps.** Most for small datasets. The error of the Bayes oracle is a limit that more pretraining
   datasets only approach.
3. **How to fit it.** Estimating the prior directly needs far fewer datasets than fitting to context-to-query
   prediction error, the way foundation models are trained.
4. **Limits of the model class.** A Gaussian kernel stays well above the oracle however many datasets are used.
5. **Mismatch.** Generators that filter out noisy datasets teach a small penalty, which undersmooths noisy data.
   A penalty that follows a noise estimate repairs most of this.
6. **Adapting and inspecting.** Weighting candidate kernels by leave-one-out error on each dataset, and measuring
   any in-context predictor, including Kumo, through the response of its predictions to its labels.
7. **Case study.** KRR pretrained only on synthetic credit tables, applied unchanged to five public credit
   portfolios and compared with tuning on each context, a generic synthetic prior, pretraining on the portfolios
   themselves, logistic regression, gradient boosting and Kumo.

The theory and further experiments are in

- A. Sudjianto (2026). *Synthetic Pretraining and In-Context Learning as Estimation of a Smoother Across Tasks.*
  SSRN working paper 7804667, <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7804667>.
- A. Sudjianto and D. Burakov (2026). *In-Context Learning in Tabular Foundation Models as Learned Kernel
  Smoothing.* Working paper.

## The code

| Path | Contents |
|---|---|
| `mtsmooth/` | Python package: KRR models, task generators, diagnostics, the credit experiment and an optional Kumo wrapper |
| `notebooks/` | Seven executed notebooks, one per section of the guide |
| `scripts/` | `notebooks_content.py` holds the notebook text and code; `build_notebooks.py` writes and executes them |
| `guide/` | LaTeX source, figures and PDF of the guide |

| Notebook | Topic | Runtime |
|---|---|---|
| `01_what_gets_learned` | What pretraining on many datasets produces | under a minute |
| `02_when_it_helps` | When it beats tuning on one's own data | about a minute |
| `03_how_to_pretrain` | Estimating the prior directly or fitting to prediction error | about a minute |
| `04_model_family_limits` | Limits set by the model class | about a minute |
| `05_mismatch_and_filtering` | Mismatch between pretraining and deployment data | about a minute |
| `06_adapt_and_diagnose` | Adapting to each dataset; inspecting any model through its label weights | a few minutes |
| `07_case_study_credit` | Synthetic pretraining for five public credit portfolios | about 15 minutes |

The main objects of `mtsmooth` share the interface `predict(Xc, yc, Xq)`, and models with shared parameters are
pretrained with `fit_tasks(tasks)`:

```python
import mtsmooth as mt
from mtsmooth.tasks import band_tasks

train = band_tasks(64, n=50, seed=1)                    # 64 related datasets
model = mt.SpectralKRR(method="moments").fit_tasks(train)
new = band_tasks(1, n=50, seed=2)[0]
pred = model.predict(new["Xc"], new["yc"], new["Xq"])
weights = mt.diagnostics.label_jacobian(model.predict, new["Xc"], new["yc"], new["Xq"][:1])
```

## Installation

Python 3.9 or later. From this folder:

```bash
python -m venv .venv
source .venv/bin/activate                      # on Windows: .venv\Scripts\activate
pip install -e ".[notebooks]"                  # numpy, scipy, pandas, matplotlib, scikit-learn, Jupyter
pip install torch                              # optional; see below
jupyter lab notebooks/
```

The notebooks also run without installing the package: they find the `mtsmooth` folder above the notebook folder.

- **PyTorch** is needed only for `SpectralKRR(method="predictive")` (Notebook 3) and for Kumo. Install the build
  for your hardware from <https://pytorch.org>. A GPU is used when PyTorch sees one, and the CPU otherwise.
- **Kumo Tabular** is optional. Install NVIDIA's `sdm` package from
  <https://github.com/NVIDIA/structured-data-models>; the released weights are downloaded on first use.
  Notebooks 6 and 7 use Kumo when it is installed and skip it otherwise; set `USE_KUMO=0` to skip it explicitly.
  `mtsmooth.tfm` uses the reference attention and normalization kernels, which also run on GPUs where the fused
  kernels fail.
- **Data.** Notebook 7 downloads five public portfolios from OpenML through scikit-learn on first use and caches
  them in scikit-learn's data folder: Give Me Some Credit (46929), Taiwan credit card default (42477), FICO HELOC
  (46932), German credit (31) and a vehicle-loan portfolio (46430). All other data are simulated.

## Rebuilding

```bash
python scripts/build_notebooks.py              # write and execute all notebooks
python scripts/build_notebooks.py 03 07        # only some
cd guide && pdflatex guide && pdflatex guide
```

Edit the notebooks in `scripts/notebooks_content.py`, not in the `.ipynb` files. `build_notebooks.py` executes
them in the Jupyter kernel named by `MTSMOOTH_KERNEL` (default `python3`), and executing a notebook also writes its
figures to `guide/figures/`. The credit experiment in `mtsmooth/credit.py` uses the code and random streams of
Chapter 6 of the book *Tabular Foundation Models from First Principles*, so its kernel ridge regression results
agree with that chapter.
