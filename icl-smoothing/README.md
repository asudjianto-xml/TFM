# In-Context Learning in Tabular Foundation Models as Learned Kernel Smoothing

Agus Sudjianto and Denis Burakov (2026). SSRN working paper 7805403,
<https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7805403>.

This folder holds the code of the paper and the outputs that its tables and figures are made from.

## The paper

A tabular foundation model fits a new dataset in a single forward pass, without changing its parameters. The paper
studies how this works in attention models small enough that every step can be written down.

- **Attention as a smoother.** A single attention head from a query to labeled context rows is a Nadaraya-Watson
  smoother, and its attention weights are the derivatives of the prediction with respect to the context labels.
  Dot-product attention gives the same smoother when embedding norms are constant.
- **Pretraining selects a bandwidth.** Pretraining on synthetic tasks selects the bandwidth that minimizes the
  task-averaged risk, and the classical bias-variance calculation predicts it from the roughness of the synthetic
  functions. A closed form gives the cost of applying a frozen bandwidth to a new function.
- **Range of tasks.** One bandwidth is close to optimal over a wide range of roughness, and fixed weights can also
  compute the bandwidth from the context, here from the variogram of the context labels.
- **Response-dependent weights.** A second attention layer that compares each label with a pilot estimate makes the
  weights depend on the responses. Its label derivatives have a closed form, and one parameter trades lower bias at
  discontinuities against negative derivative weights, more degrees of freedom and more variance on smooth
  functions. Pretraining sets that parameter.

## The code

| Script | Contents | Runtime on a CPU |
|---|---|---|
| `code/common.py` | Task priors, the attention heads, pretraining and evaluation | |
| `code/exp_single.py` | Single head: learned and closed-form bandwidths, transfer, dot-product attention (Tables 1 to 3, Figure 1) | about a minute |
| `code/exp_adaptive.py` | Fixed and variogram-based bandwidths across length scales (Tables 4 and 5, Figure 2) | about 30 seconds |
| `code/exp_bilateral.py` | Two-layer head: label derivatives, the sweep over its response parameter, grid search, smoothed keys (Table 6, Figures 3 and 4) | about 3 minutes |

`results/` holds the outputs (`single.json`, `adaptive.json`, `bilateral.json`). All scripts use PyTorch in double
precision, seed 0 for pretraining and seed 19001 for the evaluation design, tasks and noise.

## Running

Python 3.9 or later with NumPy, PyTorch and matplotlib. From the `code` folder:

```bash
mkdir -p ../figures
python exp_single.py ../results ../figures
python exp_adaptive.py ../results ../figures
python exp_bilateral.py ../results ../figures
```
