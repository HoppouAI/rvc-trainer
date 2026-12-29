"""RMVPE pitch model, 16 kHz audio in, pitch and confidence at 100 Hz out."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rvc_trainer.core.audio import mel_filterbank

HOP, N_FFT, MELS, NOTES = 160, 1024, 128, 360
THRESHOLD = 0.03


class ConvBlock(nn.Module):
    def __init__(self, a: int, b: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
            nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
        )
        if a != b:
            self.shortcut = nn.Conv2d(a, b, 1)

    def forward(self, x):
        return self.conv(x) + (self.shortcut(x) if hasattr(self, "shortcut") else x)


def blocks(a: int, b: int) -> nn.ModuleList:
    return nn.ModuleList([ConvBlock(a, b), *(ConvBlock(b, b) for _ in range(3))])


def through(layers, x):
    for layer in layers:
        x = layer(x)
    return x


# the attribute names below have to match the checkpoint
class Down(nn.Module):
    def __init__(self, a: int, b: int):
        super().__init__()
        self.conv = blocks(a, b)


class Up(nn.Module):
    def __init__(self, a: int, b: int):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(a, b, 3, stride=2, padding=1, output_padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
        )
        self.conv2 = blocks(2 * b, b)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(1)
        self.layers = nn.ModuleList(Down(a, b) for a, b in ((1, 16), (16, 32), (32, 64), (64, 128), (128, 256)))


class Stack(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)


class Unet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.intermediate = Stack([Down(256, 512), *(Down(512, 512) for _ in range(3))])
        self.decoder = Stack(Up(2 * b, b) for b in (256, 128, 64, 32, 16))

    def forward(self, x):
        x, skips = self.encoder.bn(x), []
        for layer in self.encoder.layers:
            x = through(layer.conv, x)
            skips.append(x)
            x = F.avg_pool2d(x, 2)
        for layer in self.intermediate.layers:
            x = through(layer.conv, x)
        for layer in self.decoder.layers:
            x = through(layer.conv2, torch.cat((layer.conv1(x), skips.pop()), 1))
        return x


class BiGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(3 * MELS, 256, batch_first=True, bidirectional=True)

    def forward(self, x):
        return self.gru(x)[0]


class RMVPE(nn.Module):
    def __init__(self):
        super().__init__()
        self.unet = Unet()
        self.cnn = nn.Conv2d(16, 3, 3, padding=1)
        self.fc = nn.Sequential(BiGRU(), nn.Linear(512, NOTES))
        basis = mel_filterbank(sr=16000, n_fft=N_FFT, n_mels=MELS, fmin=30, fmax=8000, htk=True)
        self.register_buffer("mel_basis", torch.from_numpy(np.asarray(basis, dtype=np.float32)), persistent=False)
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)
        self.register_buffer("cents", 20.0 * torch.arange(NOTES) + 1997.3794084376191, persistent=False)

    @classmethod
    def load(cls, path: str) -> "RMVPE":
        model = cls()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model.eval().requires_grad_(False)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """[1, samples] to the salience of every note, [frames, 360]."""
        spec = torch.stft(wav, N_FFT, HOP, window=self.window, return_complex=True).abs()
        mel = (self.mel_basis @ spec).clamp_min(1e-5).log()
        frames = mel.shape[-1]
        # reflect cannot pad by more than the clip itself
        short = -frames % 32
        mel = F.pad(mel, (0, short), mode="reflect" if short < frames else "replicate")
        x = self.cnn(self.unet(mel.transpose(1, 2).unsqueeze(1)))
        return self.fc(x.transpose(1, 2).flatten(2))[0, :frames].sigmoid()

    @torch.inference_mode()
    def infer_100hz(self, wav_16k: np.ndarray, n_frames: int) -> Tuple[np.ndarray, np.ndarray]:
        """Pitch in Hz, 0 where nothing is sung, and how sure the model is of it."""
        heard = self(torch.from_numpy(wav_16k).to(self.window.device)[None])
        conf, best = heard.max(1)
        near = (best[:, None] + torch.arange(-4, 5, device=best.device)).clamp(-1, NOTES)
        weight = F.pad(heard, (1, 1)).gather(1, near + 1)
        cents = (weight * F.pad(self.cents, (1, 1))[near + 1]).sum(1) / weight.sum(1).clamp_min(1e-9)
        f0 = torch.where(conf > THRESHOLD, 10.0 * 2.0 ** (cents / 1200.0), 0.0)
        out = torch.stack((f0, conf))[:, :n_frames]
        if out.shape[1] < n_frames:
            out = F.pad(out[None], (0, n_frames - out.shape[1]), mode="replicate")[0]
        f0, conf = out.float().cpu().numpy()
        return f0, conf
