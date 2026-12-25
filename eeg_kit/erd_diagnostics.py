"""Neurophysiological diagnostics for Motor Imagery EEG & BCI-illiteracy analysis.

Implements:
1. Jensen-bias-corrected ERD estimation (trial-wise arithmetic vs pooled power vs log-geometric).
2. Contralateral Laterality Index (LI) with Bootstrap 95% CI & permutation testing.
3. Hjorth local surface Laplacian & Welch relative bandpower (theta/alpha & Performance Potential PP).
4. Affine-Invariant Riemannian Metric (AIRM) SPD covariance separability (R-SNR = D_inter / D_intra).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.signal import welch


def erd_three_estimators(task_power: np.ndarray, base_power: np.ndarray) -> dict[str, float]:
    """Compare three ERD percentage estimators to expose Jensen right-skew bias.

    Because f(x) = 1/x is strictly convex, E[P_i / B_i] > E[P_i] / E[B_i], which can
    systematically inflate trial-wise arithmetic ERD ratios toward false ERS in
    small-sample clinical recordings.
    """
    p = np.asarray(task_power, dtype=np.float64)
    b = np.asarray(base_power, dtype=np.float64)
    if p.shape != b.shape or p.ndim != 1 or len(p) == 0:
        raise ValueError("task_power and base_power must be non-empty 1D arrays of equal length.")
    if np.any(p <= 0.0) or np.any(b <= 0.0):
        raise ValueError("Power values must be strictly positive.")

    ratios = p / b
    trial_arith = float((np.mean(ratios) - 1.0) * 100.0)
    pooled_ratio = float((np.sum(p) / np.sum(b) - 1.0) * 100.0)
    log_geom = float((np.exp(np.mean(np.log(ratios))) - 1.0) * 100.0)
    return {
        "trial_arithmetic_pct": trial_arith,
        "pooled_ratio_pct": pooled_ratio,
        "log_geometric_pct": log_geom,
        "jensen_bias_vs_pooled_pp": trial_arith - pooled_ratio,
    }


def contralateral_laterality_index(
    delta_c3_db: np.ndarray,
    delta_c4_db: np.ndarray,
    labels: np.ndarray,
    *,
    n_boot: int = 1000,
    n_perm: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute contralateral ERD Laterality Index (LI) with Bootstrap CI & permutation p-value.

    Convention (positive = canonical contralateral desynchronization):
      - Left-hand trials  (label == 0): LI_LH = mean(dP_C3 - dP_C4)
      - Right-hand trials (label == 1): LI_RH = mean(dP_C4 - dP_C3)
      - Overall LI = 0.5 * (LI_LH + LI_RH)
    """
    c3 = np.asarray(delta_c3_db, dtype=np.float64)
    c4 = np.asarray(delta_c4_db, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    lh = y == 0
    rh = y == 1
    if not np.any(lh) or not np.any(rh):
        raise ValueError("Both left-hand (0) and right-hand (1) trials are required.")

    def _li(mask_l: np.ndarray, mask_r: np.ndarray) -> tuple[float, float, float]:
        li_l = float(np.mean(c3[mask_l] - c4[mask_l]))
        li_r = float(np.mean(c4[mask_r] - c3[mask_r]))
        return 0.5 * (li_l + li_r), li_l, li_r

    obs, obs_l, obs_r = _li(lh, rh)
    rng = np.random.default_rng(seed)

    lh_idx = np.flatnonzero(lh)
    rh_idx = np.flatnonzero(rh)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        bl = rng.choice(lh_idx, size=len(lh_idx), replace=True)
        br = rng.choice(rh_idx, size=len(rh_idx), replace=True)
        boots[i] = 0.5 * (np.mean(c3[bl] - c4[bl]) + np.mean(c4[br] - c3[br]))
    ci_low, ci_high = np.percentile(boots, [2.5, 97.5])

    exceed = 0
    for _ in range(n_perm):
        perm_y = rng.permutation(y)
        val, _, _ = _li(perm_y == 0, perm_y == 1)
        if val >= obs:
            exceed += 1
    p_value = (exceed + 1.0) / (n_perm + 1.0)

    return {
        "li_overall_db": obs,
        "li_left_db": obs_l,
        "li_right_db": obs_r,
        "ci95_low_db": float(ci_low),
        "ci95_high_db": float(ci_high),
        "perm_p_one_sided": float(p_value),
    }


def hjorth_laplacian(
    signal: np.ndarray,
    center_idx: int,
    neighbor_indices: Sequence[int],
) -> np.ndarray:
    """Compute local Hjorth surface Laplacian: V_center - mean(V_neighbors)."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim < 2 or len(neighbor_indices) == 0:
        raise ValueError("signal must have shape (..., C, T) and at least one neighbor index.")
    return arr[..., center_idx, :] - np.mean(arr[..., list(neighbor_indices), :], axis=-2)


def welch_relative_bandpower(
    signal: np.ndarray,
    fs: float = 250.0,
    total_band: tuple[float, float] = (4.0, 38.0),
) -> dict[str, float]:
    """Compute relative band powers (theta, alpha, beta, low-gamma), theta/alpha & PP index."""
    arr = np.asarray(signal, dtype=np.float64)
    nperseg = min(int(2 * fs), arr.shape[-1])
    freqs, psd = welch(arr, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    if psd.ndim > 1:
        psd = psd.reshape(-1, psd.shape[-1]).mean(axis=0)

    def _band_int(f_lo: float, f_hi: float) -> float:
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        return float(np.trapezoid(psd[mask], freqs[mask])) if hasattr(np, "trapezoid") else float(np.trapz(psd[mask], freqs[mask]))

    p_tot = max(_band_int(*total_band), 1e-12)
    theta = _band_int(4.0, 8.0) / p_tot * 100.0
    alpha = _band_int(8.0, 13.0) / p_tot * 100.0
    beta = _band_int(13.0, 30.0) / p_tot * 100.0
    gamma = _band_int(30.0, 38.0) / p_tot * 100.0
    return {
        "theta_pct": theta,
        "alpha_pct": alpha,
        "beta_pct": beta,
        "gamma_pct": gamma,
        "theta_alpha_ratio": theta / max(alpha, 1e-9),
        "performance_potential_pp": (alpha + beta) / max(theta + gamma, 1e-9),
    }


def _spd_pow(mat: np.ndarray, p: float, eps: float = 1e-10) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (mat + mat.T))
    vals = np.maximum(vals, eps)
    return (vecs * (vals ** p)) @ vecs.T


def airm_distance(a: np.ndarray, b: np.ndarray, eps: float = 1e-10) -> float:
    """Affine-Invariant Riemannian Metric geodesic distance on SPD(C)."""
    inv_sqrt_a = _spd_pow(a, -0.5, eps=eps)
    mid = inv_sqrt_a @ (0.5 * (b + b.T)) @ inv_sqrt_a
    vals = np.linalg.eigvalsh(0.5 * (mid + mid.T))
    vals = np.maximum(vals, eps)
    return float(np.sqrt(np.sum(np.log(vals) ** 2)))


def karcher_mean_spd(covs: np.ndarray, max_iter: int = 30, tol: float = 1e-7) -> np.ndarray:
    """Riemannian Karcher (Fréchet) mean of a batch of SPD covariance matrices."""
    mats = np.asarray(covs, dtype=np.float64)
    mean = np.mean(mats, axis=0)
    mean = 0.5 * (mean + mean.T)
    for _ in range(max_iter):
        inv_sqrt = _spd_pow(mean, -0.5)
        sqrt = _spd_pow(mean, 0.5)
        tangent = np.zeros_like(mean)
        for c in mats:
            mid = inv_sqrt @ c @ inv_sqrt
            vals, vecs = np.linalg.eigh(0.5 * (mid + mid.T))
            vals = np.maximum(vals, 1e-10)
            tangent += (vecs * np.log(vals)) @ vecs.T
        tangent /= len(mats)
        vals, vecs = np.linalg.eigh(0.5 * (tangent + tangent.T))
        mean = sqrt @ ((vecs * np.exp(vals)) @ vecs.T) @ sqrt
        mean = 0.5 * (mean + mean.T)
        if np.linalg.norm(tangent, ord="fro") < tol:
            break
    return mean


def spd_riemannian_snr(
    covs: np.ndarray,
    labels: np.ndarray,
    *,
    n_perm: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    """Compute geometric R-SNR = D_inter / D_intra on SPD(C) with label permutation test."""
    mats = np.asarray(covs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)

    def _score(lbls: np.ndarray) -> tuple[float, float, float]:
        c0 = mats[lbls == 0]
        c1 = mats[lbls == 1]
        m0 = karcher_mean_spd(c0)
        m1 = karcher_mean_spd(c1)
        d_inter = airm_distance(m0, m1)
        d_intra = 0.5 * (
            float(np.mean([airm_distance(m, m0) for m in c0]))
            + float(np.mean([airm_distance(m, m1) for m in c1]))
        )
        return d_inter / max(d_intra, 1e-12), d_inter, d_intra

    obs_snr, obs_inter, obs_intra = _score(y)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_perm):
        snr_p, _, _ = _score(rng.permutation(y))
        if snr_p >= obs_snr:
            exceed += 1
    return {
        "r_snr": obs_snr,
        "d_inter": obs_inter,
        "d_intra": obs_intra,
        "dispersion_to_separation_ratio": obs_intra / max(obs_inter, 1e-12),
        "perm_p_one_sided": (exceed + 1.0) / (n_perm + 1.0),
    }
