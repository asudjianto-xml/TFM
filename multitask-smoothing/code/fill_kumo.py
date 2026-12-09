"""Summaries that combine the KRR results with the Kumo reference runs."""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
R = 'results'
out = {}
# --- C
from exp_shift import make_eval, risk_spec, SEED as SC
from common import BAND_Q, pad
ev = make_eval(np.random.default_rng([SC, 777]), BAND_Q)
cut = np.quantile(np.log(ev['s2']), [1 / 3, 2 / 3])
kc = pd.read_csv(f'{R}/kumo_C.csv'); kc['terc'] = np.digitize(np.log(kc.s2), cut)
out['KC_ALL'] = kc.err.mean() / kc.oracle.mean()
out['KC_LOW'] = kc[kc.terc == 0].err.mean() / kc[kc.terc == 0].oracle.mean()
out['KC_HIGH'] = kc[kc.terc == 2].err.mean() / kc[kc.terc == 2].oracle.mean()
# --- E
E = pd.read_csv(f'{R}/expE_raw.csv'); ke = pd.read_csv(f'{R}/kumo_E.csv')
FAM = ['linear', 'additive', 'interaction', 'local', 'partition']
ke['family'] = [FAM[i] for i in ke.fam]
def row(name, d):
    m = d.groupby('family').err.mean()
    return f"{name} & " + ' & '.join(f'{m[f]:.3f}' for f in FAM) + f" & {d.err.mean():.3f}\\\\"
lines = []
for meth in ['CO-select', 'PT-single', 'PT-mix', 'PT-LOO-agg', 'PT-adapt-mix', 'Family-PT-mix']:
    lines.append(row(meth, E[E.method == meth]))
lines.append('\\midrule')
lines.append(row('Kumo Tabular', ke))
out['E_TABLE'] = '\n'.join(lines)
# --- F
kf = pd.read_csv(f'{R}/kumo_F.csv'); ks = pd.read_csv(f'{R}/kumo_F_study.csv')
out['KF_S'] = kf[~kf.jump].err.mean(); out['KF_J'] = kf[kf.jump].err.mean(); out['KF_N'] = kf[kf.jump].err_near.mean()
g = ks.groupby('jump').mean()
out['KF_B'] = f"{g.bias2[False]:.3f}/{g.bias2[True]:.3f}".replace('0.', '.')
out['KF_V'] = f"{g['var'][False]:.3f}/{g['var'][True]:.3f}".replace('0.', '.')
out['KF_DF'] = f"{g.df_mc[False]:.1f}/{g.df_mc[True]:.1f}"
# KRR on the same F subsets for the text
F = pd.read_csv(f'{R}/expF_eval_raw.csv'); Fs = F[F.task < 200]
out['F_SUB'] = Fs.groupby(['method', 'jump']).err.mean().unstack().round(3).to_string()
S = pd.read_csv(f'{R}/expF_study_raw.csv'); Ss = S[S.f.isin(ks.f)]
out['F_STUDY_SUB'] = Ss.groupby(['method', 'jump'])[['bias2', 'var', 'df_mc']].mean().round(3).to_string()
# --- G
kg = pd.read_csv(f'{R}/kumo_G.csv')
out['KG_F'] = kg[kg.deploy == 'eval-filtered'].err.mean(); out['KG_U'] = kg[kg.deploy == 'eval-unfiltered'].err.mean()
out['KG_MED'] = kg.groupby('deploy').err.median().round(3).to_dict()
for k, v in out.items():
    print(f'== {k}\n{v:.3f}' if isinstance(v, float) else f'== {k}\n{v}')
pd.to_pickle(out, f'{R}/kumo_fill.pkl')
