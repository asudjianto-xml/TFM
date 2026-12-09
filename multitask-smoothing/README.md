# Synthetic Pretraining and In-Context Learning as Estimation of a Smoother Across Tasks

Agus Sudjianto (2026). SSRN working paper 7804667,
<https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7804667>.

This folder holds the code of the paper and the outputs that its tables and figures are made from.

## The paper

Synthetic pretraining for tabular prediction can be viewed as estimating a smoothing procedure from many
regression tasks, and in-context learning as applying that procedure to a new dataset. The paper studies this view
with kernel ridge regression (KRR), where each step can be computed exactly and no transformer is involved.

- **Task count and context size.** In a finite-basis model the two play different roles. No amount of pretraining
  brings the risk below the Bayes risk at a given context size, and the error from using finitely many tasks, of
  order 1/T, shrinks as the context grows.
- **Predictive pretraining.** Training on context-to-query prediction, as foundation models are trained, identifies
  the prediction operator without separating signal from noise, and needs more tasks than estimating the
  covariance directly. The shortfall grows with the signal-to-noise ratio.
- **Restriction.** Gaussian convolution with one bandwidth has a cost relative to the optimal smoother that grows
  with the context size when the signal spectrum is finite. KRR with a Gaussian kernel and a free ridge is a
  different family, and its cost is measured with a random design.
- **Deployment risk** splits into finite pretraining, mismatch between synthetic and deployment tasks, and the
  restriction imposed by the estimator family.
- **The SDM generator** used to train NVIDIA Kumo Tabular. Its task filter mainly removes noisy tasks, and penalties
  learned on filtered tasks undersmooth unfiltered data. Penalties and kernel weights that depend on context
  statistics are less affected.
- **Adaptation.** Aggregating candidate kernels by leave-one-out error recovers most of the benefit of knowing the
  task family, and nonstationary kernels reduce error near discontinuities at a small cost on smooth functions.
  The released Kumo model is used as a reference throughout.

## The code

| Script | Experiment | Section of the paper |
|---|---|---|
| `code/exp_sequence.py` | A: task count and context size in the sequence model; D: exact restriction cost | 10.1, 6 |
| `code/exp_krr.py` | B: KRR with a random design (RBF and spectral kernels, predictive and moment fits) | 10.2 |
| `code/exp_krr_eb.py` | B: the empirical-Bayes rows, on the same tasks (run after `exp_krr.py`) | 10.2 |
| `code/exp_shift.py` | C: heterogeneous noise, a replica of the SDM filter, adaptive penalties, spectral shift | 10.3 |
| `code/exp_multi.py` | E: multivariate task families, leave-one-out aggregation, adaptive mixture | 10.4 |
| `code/exp_local.py` | F: discontinuous functions, nonstationary kernel, bilateral NW, Jacobians | 10.5 |
| `code/exp_sdm.py` | G: tasks from the SDM generator, filtered and unfiltered | 10.6 |
| `code/kumo_eval.py`, `code/fill_kumo.py` | Kumo Tabular on experiments C, E, F and G | 10.3 to 10.6 |
| `code/make_figs.py` | The figures, from the saved outputs | |

`code/common.py` holds the function prior, the RBF and spectral KRR fits and the moment estimator;
`code/multi.py` the candidate kernels and the pretrained single, mixture, aggregation and adaptive procedures;
`code/sdm_tasks.py` the sampling of SDM tasks, which follows the loader's acceptance logic (`should_drop` on the
first five attempts) with a fixed row count, context fraction and column cap.

`results/` holds every output the paper's numbers come from, including the sampled tasks of experiments E, F and G
(`.npz`, `.pkl`), so the Kumo evaluation and the figures can be rerun without resampling. The base seed is
20261209.

## Running

Python 3.10 or later with NumPy, SciPy, pandas, scikit-learn, matplotlib and PyTorch (double precision; a GPU is
used for Kumo when available). Experiment G and Kumo need NVIDIA's `sdm` package at the commit used in the paper:

```bash
pip install numpy scipy pandas scikit-learn matplotlib torch
pip install "git+https://github.com/NVIDIA/structured-data-models@3141ce963b26751f3ecad6a008089e963f624c35"
```

From this folder:

```bash
python code/exp_sequence.py results        # A and D
python code/exp_krr.py results             # B
python code/exp_krr_eb.py results          # B, empirical-Bayes rows
python code/exp_shift.py results           # C
python code/exp_multi.py results           # E
python code/exp_local.py results           # F
python code/exp_sdm.py results             # G
python code/kumo_eval.py results C,E,F,G   # Kumo reference
python code/fill_kumo.py                   # Kumo summaries -> results/kumo_fill.pkl
mkdir -p figures && python code/make_figs.py results figures
```

Kumo's default ensemble is randomized, so each task gets a seeded generator. On some GPUs (for example AMD ROCm
builds) SDM's Triton kernels and PyTorch's fused attention fail; `kumo_eval.py` then uses the reference
normalization and the math attention backend, which compute the same model.
