# EEG Signal Processing & MI-BCI Neurophysiological Diagnostics Kit

A clean, reproducible Python (+ MATLAB/EEGLAB template) toolkit for **leak-free EEG preprocessing, learnable frequency-band filtering, and quantitative Motor Imagery (MI-BCI) neurophysiological diagnostics**—designed to diagnose low-response / BCI-illiteracy mechanisms beyond black-box accuracy.

> **Privacy Notice**: All unit tests and examples use synthetic signals. No private hospital/clinical recordings or unpublished model checkpoints are included.

---

## Core Modules

| Module | Purpose | Highlights |
| :--- | :--- | :--- |
| `eeg_kit/sinc_conv.py` | Learnable bandpass front-end | Parameterized Hamming-windowed `SincConvEEG` PyTorch layer (`[B, C, T] → [B, F, C, T]`) with strict logit-bounded frequency ordering (`f_min < low < high < f_max`) |
| `eeg_kit/erd_diagnostics.py` | Multi-dimensional MI diagnostics | 1) **3-estimator Jensen-bias-corrected ERD** (trial arithmetic vs pooled ratio vs log-geometric)<br>2) **Contralateral Laterality Index (LI)** with Bootstrap 95% CI & permutation p-value<br>3) **Hjorth Local Laplacian** & Welch relative bandpower ($\theta/\alpha$ arousal ratio & Performance Potential $PP$)<br>4) **SPD Covariance Riemannian SNR** ($D_{\mathrm{inter}} / D_{\mathrm{intra}}$ under AIRM geodesic distance) |
| `eeg_kit/leakfree_ica.py` | Zero-leakage classification ICA | Fits FastICA and EOG correlation ranking **strictly on training-fold trials** and subtracts frozen artifact subspaces on held-out validation/test folds |
| `matlab/eeglab_fold_ica_template.m` | MATLAB / EEGLAB parity template | Generic fold-isolated Extended Infomax (`runica`) template preserving PCA residual dimensions without test-fold peeking |

---

## Why These Diagnostics Matter in Clinical MI-BCI

1. **Preventing Fold Leakage in ICA**: Fitting ICA across the full recording leaks test-trial statistics into spatial unmixing filters. `FoldIsolatedEOGICA` and `eeglab_fold_ica_template.m` strictly isolate ICA fitting to inner training folds.
2. **Correcting Jensen Positive Bias in Small-Sample ERD**: Computing trial-wise $\frac{1}{N}\sum(P_i/B_i - 1)$ suffers from Jensen's inequality ($\mathbb{E}[1/X] > 1/\mathbb{E}[X]$), which can turn weak ERD into apparent ERS when baselines fluctuate. Comparing pooled power ratio and log-geometric ratio exposes true anomalous synchronization.
3. **Separating Physiological Subtypes**: Combining local Laplacian resting spectral metrics, laterality index permutation tests, and sensorimotor SPD Riemannian separability ($D_{\mathrm{inter}}/D_{\mathrm{intra}}$) distinguishes resting floor-effect, low arousal, frequency-peak shift, and execution-blockage subtypes.

---

## Quick Start

```bash
pip install -r requirements.txt
pytest -v
```

---

## License

MIT License.
