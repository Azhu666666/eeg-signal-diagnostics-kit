"""EEG signal processing, learnable SincConv, and MI-BCI neurophysiological diagnostics."""

from .erd_diagnostics import (
    airm_distance,
    contralateral_laterality_index,
    erd_three_estimators,
    hjorth_laplacian,
    karcher_mean_spd,
    spd_riemannian_snr,
    welch_relative_bandpower,
)
from .leakfree_ica import FoldIsolatedEOGICA
from .sinc_conv import SincConvEEG

__all__ = [
    "SincConvEEG",
    "FoldIsolatedEOGICA",
    "erd_three_estimators",
    "contralateral_laterality_index",
    "hjorth_laplacian",
    "welch_relative_bandpower",
    "airm_distance",
    "karcher_mean_spd",
    "spd_riemannian_snr",
]
