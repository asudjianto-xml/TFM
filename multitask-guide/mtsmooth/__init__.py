"""mtsmooth: multi-task training as learning a smoother, with kernel ridge regression.

Companion code for the practitioner guide.  See notebooks/ for worked examples.
"""
from . import kernels, tasks, models, diagnostics, plotting, tfm, credit  # noqa: F401
from .models import (FixedKRR, TunedKRR, PretrainedKRR, SpectralKRR, AdaptivePenalty, LOOAggregate,  # noqa: F401
                     SklearnInContext, Standardized, evaluate)

__version__ = '0.1.0'
