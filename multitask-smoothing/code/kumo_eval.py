"""Kumo Tabular (small regressor, HF nvidia/Kumo-Tabular v1.0.1) as a comparator on the
evaluation tasks of Experiments C, E, F and G.  Point prediction = mean of the 999
predicted quantiles.  On the ROCm build used here the fused SDPA kernels and SDM's
Triton kernels leave a HIP launch error, so both are disabled (math SDPA backend and
the plain PyTorch fallbacks); the model weights and code are unchanged.  Kumo's default
ensemble draws random permutations, so each task uses a generator seeded by its index."""
import os, sys, pickle, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
import sdm
import sdm._kernels.rms_norm_cast as _K1, sdm._kernels.segment_multi_reduce as _K2
from torch.nn.attention import sdpa_kernel, SDPBackend
_K1._triton_rms_norm_cast = None; _K2._triton_segment_multi_reduce = None

OUT = sys.argv[1] if len(sys.argv) > 1 else 'results'
WHICH = sys.argv[2].split(',') if len(sys.argv) > 2 else ['C', 'E', 'F', 'G']
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 20261209
_calls = [0]
MODEL = sdm.models.KumoTabular(task='regression', size='small', device=DEV)


def predict(Xc, yc, Xq, cat=None):
    d = Xc.shape[1]
    cols = [f'x{j}' for j in range(d)]
    df = pd.DataFrame(np.vstack([Xc, Xq]), columns=cols)
    df['target'] = np.r_[yc, np.zeros(len(Xq))]
    over = {c: 'categorical' for c, is_cat in zip(cols, cat if cat is not None else [False] * d) if is_cat}
    t = sdm.TableTensor.from_pandas(df=df, stypes=sdm.infer_stypes(df, overrides={**over, 'target': 'numerical'}),
                                    device=DEV)
    n = len(Xc)
    g = torch.Generator(device=DEV).manual_seed(SEED + _calls[0]); _calls[0] += 1
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        out = MODEL(x_context=t[:n].drop_columns('target'), y_context=t[:n, 'target'],
                    x_query=t[n:].drop_columns('target'), generator=g)
    return out.numerical.double().cpu().numpy().mean(1)


if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get("KT", 32)))
    t0 = time.time()
    if 'C' in WHICH:
        from exp_shift import make_eval, risk_spec, SEED as SC
        from common import BAND_Q, pad, XGRID
        ev = make_eval(np.random.default_rng([SC, 777]), BAND_Q)
        orc = risk_spec(ev, pad(BAND_Q), ev['s2'])
        rows = []
        for t in range(len(ev['s2'])):
            p = predict(ev['xc'][t][:, None], ev['yc'][t], XGRID[:, None])
            rows.append(dict(task=t, s2=ev['s2'][t], err=np.mean((p - ev['fg'][t]) ** 2), oracle=orc[t]))
        pd.DataFrame(rows).to_csv(f'{OUT}/kumo_C.csv', index=False); print('C', time.time() - t0, flush=True)
    if 'E' in WHICH:
        E = np.load(f'{OUT}/expE_eval_tasks.npz'); n = int(E['n'])
        idx = np.arange(len(E['fam']))
        rows = []
        for t in idx:
            p = predict(E['X'][t][:n], E['y'][t][:n], E['X'][t][n:])
            rows.append(dict(task=int(t), fam=int(E['fam'][t]), err=np.mean((p - E['f'][t][n:]) ** 2)))
        pd.DataFrame(rows).to_csv(f'{OUT}/kumo_E.csv', index=False); print('E', time.time() - t0, flush=True)
    if 'F' in WHICH:
        from common import XGRID
        F = np.load(f'{OUT}/expF_eval_tasks.npz')
        rows = []
        for t in range(len(F['has'])):
            p = predict(F['xc'][t][:, None], F['yc'][t], XGRID[:, None])
            e = (p - F['fg'][t]) ** 2
            near = np.zeros(256, bool)
            for j in range(2):
                if np.isfinite(F['J'][t, j]):
                    near |= np.abs(XGRID - F['J'][t, j]) < 0.03
            rows.append(dict(task=t, jump=bool(F['has'][t]), err=e.mean(),
                             err_near=e[near].mean() if near.any() else np.nan, err_away=e[~near].mean()))
        pd.DataFrame(rows).to_csv(f'{OUT}/kumo_F.csv', index=False)
        S = np.load(f'{OUT}/expF_study_tasks.npz'); noise = np.load(f'{OUT}/expF_study_noise.npy')
        R = 50; S2 = 0.5
        sel = range(len(S['has']))
        srows = []
        for t in sel:
            xc = S['xc'][t]; xq = np.r_[xc, XGRID][:, None]
            P = np.array([predict(xc[:, None], S['fc'][t] + noise[r, t], xq) for r in range(R)])
            Pc, Pg = P[:, :len(xc)], P[:, len(xc):]
            Y = S['fc'][t][None] + noise[:R, t]
            srows.append(dict(f=t, jump=bool(S['has'][t]), bias2=((Pg.mean(0) - S['fg'][t]) ** 2).mean(),
                              var=Pg.var(0, ddof=1).mean(),
                              df_mc=((Pc - Pc.mean(0)) * (Y - Y.mean(0))).sum() / (R - 1) / S2))
        pd.DataFrame(srows).to_csv(f'{OUT}/kumo_F_study.csv', index=False); print('F', time.time() - t0, flush=True)
    if 'G' in WHICH:
        with open(f'{OUT}/expG_tasks.pkl', 'rb') as fh:
            G = pickle.load(fh)
        rows = []
        for name, ts in G.items():
            for i, t in enumerate(ts):
                n = 128
                y = t['y']                                    # context-standardized target
                p = predict(t['raw_X'][:n], y[:n], t['raw_X'][n:], t['cat'])
                rows.append(dict(deploy=name, task=i, err=np.mean((p - y[n:]) ** 2)))
        pd.DataFrame(rows).to_csv(f'{OUT}/kumo_G.csv', index=False); print('G', time.time() - t0, flush=True)
