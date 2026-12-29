"""Spectrograms and mels the way RVC trains on them."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mel_filters(rate: int, n_fft: int, mels: int) -> torch.Tensor:
    """Slaney mel filters from 0 Hz to half the rate."""
    def to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        return np.where(f >= 1000.0, 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) / (np.log(6.4) / 27.0), f * 3.0 / 200.0)

    def to_hz(m):
        return np.where(m >= 15.0, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), m * 200.0 / 3.0)

    edges = to_hz(np.linspace(0.0, to_mel(rate / 2.0), mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1.0 / rate)
    up = (bins - edges[:-2, None]) / np.diff(edges)[:-1, None]
    down = (edges[2:, None] - bins) / np.diff(edges)[1:, None]
    bank = np.maximum(0.0, np.minimum(up, down)) * (2.0 / (edges[2:] - edges[:-2]))[:, None]
    return torch.from_numpy(bank.astype(np.float32))


class Spectral(nn.Module):
    def __init__(self, rate: int, n_fft: int, hop: int, mels: int):
        super().__init__()
        self.n_fft, self.hop, self.pad = n_fft, hop, (n_fft - hop) // 2
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.register_buffer("bank", mel_filters(rate, n_fft, mels), persistent=False)

    def spec(self, wave: torch.Tensor) -> torch.Tensor:
        """Magnitudes of audio that already carries ``pad`` samples of context on both sides."""
        found = torch.stft(wave, self.n_fft, self.hop, self.n_fft, self.window, center=False, return_complex=True)
        return torch.sqrt(found.real.square() + found.imag.square() + 1e-6)

    def mel(self, wave: torch.Tensor) -> torch.Tensor:
        spec = self.spec(F.pad(wave[:, None], (self.pad, self.pad), "reflect")[:, 0])
        return torch.log(torch.matmul(self.bank, spec).clamp(min=1e-5))
