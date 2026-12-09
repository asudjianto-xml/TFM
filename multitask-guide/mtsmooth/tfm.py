"""Optional: a tabular foundation model (NVIDIA Kumo Tabular) with the same predict(Xc, yc, Xq) interface.

Requires the `sdm` package from https://github.com/NVIDIA/structured-data-models and downloads the
released weights on first use.  Returns None when it is not installed, so notebooks can skip it.
"""
import numpy as np


def kumo_predictor(size='small', device=None, seed=20261209):
    try:
        import torch
        import pandas as pd
        import sdm
        import sdm._kernels.rms_norm_cast as k1
        import sdm._kernels.segment_multi_reduce as k2
        from torch.nn.attention import sdpa_kernel, SDPBackend
    except Exception:
        return None
    # The fused attention and Triton kernels fail on some ROCm builds; the reference paths give the same model.
    k1._triton_rms_norm_cast = None
    k2._triton_segment_multi_reduce = None
    dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model = sdm.models.KumoTabular(task='regression', size=size, device=dev)

    def predict(Xc, yc, Xq):
        Xc, Xq = np.atleast_2d(Xc), np.atleast_2d(Xq)
        cols = [f'x{j}' for j in range(Xc.shape[1])]
        df = pd.DataFrame(np.vstack([Xc, Xq]), columns=cols)
        df['target'] = np.concatenate([yc, np.zeros(len(Xq))])
        stypes = sdm.infer_stypes(df)
        stypes['target'] = sdm.Stype.numerical      # 0/1 labels would otherwise be read as classes
        t = sdm.TableTensor.from_pandas(df=df, stypes=stypes, device=dev)
        n = len(yc)
        g = torch.Generator(device=dev).manual_seed(seed)   # Kumo's default ensemble is randomized
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            out = model(x_context=t[:n].drop_columns('target'), y_context=t[:n, 'target'],
                        x_query=t[n:].drop_columns('target'), generator=g)
        return out.numerical.double().cpu().numpy().mean(1)   # mean of the predicted quantiles

    return predict
