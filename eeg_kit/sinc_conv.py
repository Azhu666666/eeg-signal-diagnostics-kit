"""Parameterized learnable Sinc bandpass convolution layer for multi-channel EEG.

Input shape:  [B, C, T]
Output shape: [B, F, C, T]  (F learnable bandpass filters shared across all C channels)

Guarantees strict ordering f_min < low < high < f_max with minimum bandwidth >= min_band
via unconstrained logit parameterization.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SincConvEEG(nn.Module):
    """Learnable Hamming-windowed Sinc bandpass filterbank for EEG signals."""

    def __init__(
        self,
        init_bands: list[tuple[float, float]] | torch.Tensor,
        fs: float = 250.0,
        kernel_size: int = 251,
        f_min: float = 1.0,
        f_max: float = 45.0,
        min_band: float = 2.0,
    ) -> None:
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 != 1:
            raise ValueError("kernel_size must be an odd integer >= 3.")
        if not (0.0 <= f_min < f_max < fs / 2.0):
            raise ValueError("Require 0 <= f_min < f_max < fs / 2.")
        if not (0.0 < min_band < f_max - f_min):
            raise ValueError("min_band exceeds valid frequency span.")

        bands = torch.as_tensor(init_bands, dtype=torch.float32)
        if bands.ndim != 2 or bands.shape[1] != 2 or len(bands) == 0:
            raise ValueError("init_bands must have shape [F, 2].")
        low, high = bands[:, 0], bands[:, 1]
        if not bool(((low > f_min) & (high < f_max) & (high - low > min_band)).all()):
            raise ValueError("All initial bands must lie strictly within (f_min, f_max) with width > min_band.")

        self.fs = float(fs)
        self.kernel_size = int(kernel_size)
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        self.min_band = float(min_band)
        self.n_filters = len(bands)

        p_low = (low - f_min) / (f_max - f_min - min_band)
        p_band = (high - low - min_band) / (f_max - low - min_band)
        self.raw_low = nn.Parameter(torch.logit(p_low))
        self.raw_band = nn.Parameter(torch.logit(p_band))

        n = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
        self.register_buffer("n", n)
        self.register_buffer("window", torch.hamming_window(kernel_size, periodic=False))

    def cutoff_hz(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return constrained (low_hz, high_hz) cutoffs of shape [F]."""
        low = self.f_min + (self.f_max - self.f_min - self.min_band) * torch.sigmoid(self.raw_low)
        high = low + self.min_band + (self.f_max - low - self.min_band) * torch.sigmoid(self.raw_band)
        return low, high

    def kernels(self) -> torch.Tensor:
        """Synthesize [F, L] Hamming-windowed bandpass impulse responses."""
        low, high = self.cutoff_hz()
        low_norm = low[:, None] / self.fs
        high_norm = high[:, None] / self.fs
        h = 2.0 * high_norm * torch.sinc(2.0 * high_norm * self.n) - 2.0 * low_norm * torch.sinc(
            2.0 * low_norm * self.n
        )
        return h * self.window

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("Input tensor must have shape [B, C, T].")
        b, c, t = x.shape
        h = self.kernels()[:, None, :]  # [F, 1, L]
        y = F.conv1d(x.reshape(b * c, 1, t), h, padding=self.kernel_size // 2)
        return y.reshape(b, c, self.n_filters, t).permute(0, 2, 1, 3)
