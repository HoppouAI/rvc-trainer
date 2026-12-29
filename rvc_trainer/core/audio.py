"""Mel filterbanks and the 100 Hz loudness features, unchanged from HSVC."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _hz_to_mel_slaney(frequencies: np.ndarray | float) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    freqs = np.asarray(frequencies, dtype=np.float64)
    mels = freqs / f_sp
    return np.where(
        freqs >= min_log_hz,
        min_log_mel + np.log(np.maximum(freqs, min_log_hz) / min_log_hz) / logstep,
        mels,
    )


def _mel_to_hz_slaney(mels: np.ndarray | float) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    mels_arr = np.asarray(mels, dtype=np.float64)
    freqs = f_sp * mels_arr
    return np.where(
        mels_arr >= min_log_mel,
        min_log_hz * np.exp(logstep * (mels_arr - min_log_mel)),
        freqs,
    )


def mel_frequencies(n_mels: int = 128, fmin: float = 0.0, fmax: float = 11025.0) -> np.ndarray:
    """Compute Slaney-scale Mel center frequencies in Hz (exact librosa-compatible formula)."""
    min_mel = float(_hz_to_mel_slaney(fmin))
    max_mel = float(_hz_to_mel_slaney(fmax))
    mels = np.linspace(min_mel, max_mel, int(n_mels), dtype=np.float64)
    return _mel_to_hz_slaney(mels)


def mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
    *,
    htk: bool = False,
) -> np.ndarray:
    """Build a Slaney-normalized triangular Mel filterbank matrix of shape ``[n_mels, n_fft // 2 + 1]``."""
    if fmax is None:
        fmax = float(sr) / 2.0
    # Match the original librosa filterbank's float32 rounding before
    # normalization. Casting only at the end changes the trained loss.
    weights = np.zeros((int(n_mels), 1 + int(n_fft) // 2), dtype=np.float32)
    fftfreqs = np.fft.rfftfreq(n=int(n_fft), d=1.0 / float(sr))
    if htk:
        mel_min, mel_max = 2595.0 * np.log10(1.0 + np.asarray([fmin, fmax]) / 700.0)
        mels = np.linspace(mel_min, mel_max, int(n_mels) + 2)
        mel_f = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    else:
        mel_f = mel_frequencies(int(n_mels) + 2, fmin=float(fmin), fmax=float(fmax))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    for i in range(int(n_mels)):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : int(n_mels) + 2] - mel_f[: int(n_mels)])
    weights *= enorm[:, np.newaxis]
    return weights


@torch.no_grad()
def compute_energy_100hz_torch(
    wav: torch.Tensor, sr: int, n_frames: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch 100 Hz RMS ``energy_db`` and >3 kHz ``hf_energy_db`` extractor (GPU or CPU)."""
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    wav_f = wav.float()
    hop = max(1, sr // 100)
    win = hop * 2
    pad = hop // 2
    needed = (n_frames - 1) * hop + win
    w_pad = F.pad(wav_f, (pad, max(0, needed - wav_f.shape[-1] - pad + hop)))
    frames = w_pad.unfold(-1, win, hop)[:, :n_frames, :]
    rms = torch.sqrt(frames.pow(2).mean(dim=-1) + 1e-12)
    energy_db = 20.0 * torch.log10(rms.clamp_min(1e-6))

    n_fft = 1024 if sr >= 32000 else 512
    win_stft = min(n_fft, win)
    window = torch.hann_window(win_stft, device=wav.device, dtype=torch.float32)
    spec = torch.stft(
        wav_f, n_fft=n_fft, hop_length=hop, win_length=win_stft, window=window, center=True, return_complex=True
    ).abs()
    hf_bin = int(round(3000.0 * n_fft / float(sr)))
    hf_spec = spec[:, hf_bin:, :n_frames]
    if hf_spec.shape[-1] < n_frames:
        hf_spec = F.pad(hf_spec, (0, n_frames - hf_spec.shape[-1]), mode="replicate")
    scale = float(n_fft) / 2.0
    # Normalize >3 kHz power to the 48 kHz reference STFT grid (n_fft=1024, win=960, 449 bins)
    # so 16k/24k/32k/40k/44.1k inputs match 48k hf_energy_db calibration without narrowband bias.
    # At 48 kHz this simplifies identically to mean((hf_spec / scale)^2).
    win_norm = (float(win_stft) / float(n_fft)) / (960.0 / 1024.0)
    bw_ratio = (float(sr) / float(n_fft)) / (48000.0 / 1024.0)
    hf_power = (hf_spec / scale).pow(2).sum(dim=1) * bw_ratio / (449.0 * (win_norm * win_norm))
    hf_rms = torch.sqrt(hf_power + 1e-12)
    hf_energy_db = 20.0 * torch.log10(hf_rms.clamp_min(1e-6))
    return energy_db, hf_energy_db
