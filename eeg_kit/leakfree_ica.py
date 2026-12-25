"""Fold-isolated zero-leakage EOG ICA cleaning for EEG classification pipelines.

Key methodological discipline:
- ICA unmixing/mixing matrices and EOG-correlated artifact indices are fitted
  STRICTLY on training-fold trials.
- Validation and test folds are cleaned solely by subtracting the frozen
  training-fold artifact subspace: X_clean = X - A[:, exc] @ (W[exc, :] @ (X - mu)),
  preserving full channel dimensionality without peeking at test statistics.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import FastICA


class FoldIsolatedEOGICA:
    """Train-only FastICA artifact remover with EOG correlation ranking."""

    def __init__(
        self,
        n_components: int = 15,
        corr_threshold: float = 0.35,
        max_exclude: int = 3,
        random_state: int = 42,
    ) -> None:
        self.n_components = int(n_components)
        self.corr_threshold = float(corr_threshold)
        self.max_exclude = int(max_exclude)
        self.random_state = int(random_state)

        self.mean_: np.ndarray | None = None
        self.unmixing_: np.ndarray | None = None
        self.mixing_: np.ndarray | None = None
        self.excluded_indices_: list[int] = []
        self.max_eog_corr_: np.ndarray | None = None

    @staticmethod
    def _concat_trials(x: np.ndarray) -> np.ndarray:
        """Convert (N, C, T) -> (C, N*T)."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError("Expected 3D array of shape (N_trials, C_channels, T_samples).")
        return np.transpose(arr, (1, 0, 2)).reshape(arr.shape[1], -1)

    def fit(self, train_eeg: np.ndarray, train_eog: np.ndarray) -> "FoldIsolatedEOGICA":
        """Fit FastICA and choose EOG artifact components strictly on training data."""
        eeg_2d = self._concat_trials(train_eeg)  # (C, M)
        eog_2d = self._concat_trials(train_eog)  # (K_eog, M)
        if eeg_2d.shape[1] != eog_2d.shape[1]:
            raise ValueError("train_eeg and train_eog must share sample count N*T.")

        self.mean_ = eeg_2d.mean(axis=1, keepdims=True)
        centered = eeg_2d - self.mean_
        n_comp = min(self.n_components, centered.shape[0])

        ica = FastICA(n_components=n_comp, random_state=self.random_state, max_iter=500, tol=1e-4)
        sources = ica.fit_transform(centered.T).T  # (n_comp, M)

        self.unmixing_ = ica.components_  # (n_comp, C)
        self.mixing_ = ica.mixing_  # (C, n_comp)

        # Rank components by maximum |Pearson r| across EOG channels
        corrs = np.zeros(n_comp, dtype=np.float64)
        for i in range(n_comp):
            s = sources[i]
            s_std = np.std(s)
            if s_std <= 1e-12:
                continue
            max_r = 0.0
            for j in range(eog_2d.shape[0]):
                e = eog_2d[j]
                e_std = np.std(e)
                if e_std <= 1e-12:
                    continue
                r = abs(float(np.corrcoef(s, e)[0, 1]))
                if np.isfinite(r):
                    max_r = max(max_r, r)
            corrs[i] = max_r

        self.max_eog_corr_ = corrs
        candidates = [int(i) for i in np.argsort(-corrs) if corrs[i] >= self.corr_threshold]
        self.excluded_indices_ = candidates[: self.max_exclude]
        return self

    def transform(self, eeg: np.ndarray) -> np.ndarray:
        """Apply frozen training-fold artifact subtraction to any split (N, C, T)."""
        if self.mean_ is None or self.unmixing_ is None or self.mixing_ is None:
            raise RuntimeError("Call fit() on training trials before transform().")
        arr = np.asarray(eeg, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError("Expected 3D array (N, C, T).")
        if not self.excluded_indices_:
            return arr.copy()

        n_trials, n_ch, n_t = arr.shape
        flat = self._concat_trials(arr)
        exc = self.excluded_indices_
        artifact = self.mixing_[:, exc] @ (self.unmixing_[exc, :] @ (flat - self.mean_))
        cleaned = flat - artifact
        return cleaned.reshape(n_ch, n_trials, n_t).transpose(1, 0, 2)
