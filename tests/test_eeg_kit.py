"""Unit tests for EEG signal processing, SincConvEEG, and MI-BCI diagnostics."""

from __future__ import annotations

import numpy as np
import torch

from eeg_kit import (
    FoldIsolatedEOGICA,
    SincConvEEG,
    airm_distance,
    contralateral_laterality_index,
    erd_three_estimators,
    hjorth_laplacian,
    spd_riemannian_snr,
    welch_relative_bandpower,
)


def test_sincconv_eeg_shape_frequency_bounds_and_grad():
    bands = [(4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 40.0)]
    layer = SincConvEEG(init_bands=bands, fs=250.0, kernel_size=125)
    low, high = layer.cutoff_hz()
    assert torch.allclose(low, torch.tensor([4.0, 8.0, 13.0, 30.0]), atol=1e-3)
    assert torch.allclose(high, torch.tensor([8.0, 13.0, 30.0, 40.0]), atol=1e-3)

    x = torch.randn(2, 22, 500, requires_grad=True)
    y = layer(x)
    assert y.shape == (2, 4, 22, 500)
    y.pow(2).mean().backward()
    assert layer.raw_low.grad is not None and torch.isfinite(layer.raw_low.grad).all()
    assert layer.raw_band.grad is not None and torch.isfinite(layer.raw_band.grad).all()


def test_erd_jensen_positive_bias_demonstration():
    rng = np.random.default_rng(0)
    # True slight ERD (-15%), but noisy trial baselines create strong positive Jensen bias
    base = rng.lognormal(mean=0.0, sigma=0.8, size=60)
    task = 0.85 * rng.lognormal(mean=0.0, sigma=0.8, size=60)
    res = erd_three_estimators(task, base)
    assert res["trial_arithmetic_pct"] > res["pooled_ratio_pct"]
    assert res["jensen_bias_vs_pooled_pp"] > 0.0
    assert res["log_geometric_pct"] < 0.0


def test_contralateral_laterality_index_detects_canonical_erd():
    rng = np.random.default_rng(7)
    labels = np.array([0] * 30 + [1] * 30)
    # Canonical: left hand suppresses C4 (-2 dB), right hand suppresses C3 (-2 dB)
    c3 = np.where(labels == 1, -2.0, 0.0) + rng.normal(0, 0.5, 60)
    c4 = np.where(labels == 0, -2.0, 0.0) + rng.normal(0, 0.5, 60)
    res = contralateral_laterality_index(c3, c4, labels, n_boot=300, n_perm=300, seed=7)
    assert res["li_overall_db"] > 1.5
    assert res["ci95_low_db"] > 0.0
    assert res["perm_p_one_sided"] < 0.01


def test_hjorth_laplacian_and_welch_relative_bandpower():
    fs = 250.0
    t = np.arange(1000) / fs
    common_noise = 10.0 * np.sin(2 * np.pi * 6.0 * t)
    local_alpha = 5.0 * np.sin(2 * np.pi * 10.0 * t)
    eeg = np.tile(common_noise, (5, 1))
    eeg[0] += local_alpha

    lap = hjorth_laplacian(eeg, center_idx=0, neighbor_indices=[1, 2, 3, 4])
    assert np.allclose(lap, local_alpha, atol=1e-10)

    bp = welch_relative_bandpower(lap, fs=fs)
    assert bp["alpha_pct"] > 90.0
    assert bp["theta_alpha_ratio"] < 0.1
    assert bp["performance_potential_pp"] > 10.0


def test_spd_riemannian_snr_separates_two_covariance_classes():
    rng = np.random.default_rng(42)
    c = 6
    a0 = np.diag([3.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    a1 = np.diag([1.0, 3.0, 1.0, 1.0, 1.0, 1.0])
    assert airm_distance(a0, a0) < 1e-9
    assert airm_distance(a0, a1) > 1.0

    covs = []
    labels = []
    for i in range(24):
        lbl = i % 2
        base = a0 if lbl == 0 else a1
        x = (np.linalg.cholesky(base) @ rng.normal(0, 1, (c, 400)))
        covs.append((x @ x.T) / 399.0 + 1e-3 * np.eye(c))
        labels.append(lbl)
    res = spd_riemannian_snr(np.asarray(covs), np.asarray(labels), n_perm=100, seed=42)
    assert res["r_snr"] > 1.0
    assert res["perm_p_one_sided"] < 0.05


def test_fold_isolated_eog_ica_removes_blink_without_test_leakage():
    rng = np.random.default_rng(11)
    n_tr, n_te, n_ch, n_t = 16, 8, 8, 250
    # Super-Gaussian impulsive blink waveform (realistic non-Gaussian EOG source for FastICA)
    eog_tr = rng.laplace(0.0, 5.0, size=(n_tr, 1, n_t)) ** 3
    eog_te = rng.laplace(0.0, 5.0, size=(n_te, 1, n_t)) ** 3
    eog_tr = eog_tr / np.std(eog_tr) * 15.0
    eog_te = eog_te / np.std(eog_te) * 15.0

    mix_vec = np.array([1.2, 0.9, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0])[None, :, None]
    brain_tr = rng.normal(0, 1.0, size=(n_tr, n_ch, n_t))
    brain_te = rng.normal(0, 1.0, size=(n_te, n_ch, n_t))
    eeg_tr = brain_tr + mix_vec * eog_tr
    eeg_te = brain_te + mix_vec * eog_te

    cleaner = FoldIsolatedEOGICA(n_components=8, corr_threshold=0.5, max_exclude=2, random_state=42)
    cleaner.fit(eeg_tr, eog_tr)
    assert len(cleaner.excluded_indices_) >= 1

    cleaned_te = cleaner.transform(eeg_te)
    raw_corr = abs(np.corrcoef(eeg_te[:, 0, :].ravel(), eog_te[:, 0, :].ravel())[0, 1])
    clean_corr = abs(np.corrcoef(cleaned_te[:, 0, :].ravel(), eog_te[:, 0, :].ravel())[0, 1])
    assert raw_corr > 0.9
    assert clean_corr < 0.15
