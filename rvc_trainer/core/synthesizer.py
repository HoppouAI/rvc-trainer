"""The RVC network (HiFi-GAN with pitch), written to be recorded once and replayed."""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from rvc_trainer.core.fused import Bend, Hop
from rvc_trainer.core.layers import SLOPE, Conv, NormedConv, NormedUpsample, WaveNet

WINDOW = 10

RATES: Dict[int, dict] = {
    32000: dict(hop=320, n_fft=1024, mels=80, up=[10, 8, 2, 2], kernels=[20, 16, 4, 4], segment=12800),
    40000: dict(hop=400, n_fft=2048, mels=125, up=[10, 10, 2, 2], kernels=[16, 16, 4, 4], segment=12800),
    48000: dict(hop=480, n_fft=2048, mels=128, up=[12, 10, 2, 2], kernels=[24, 20, 4, 4], segment=17280),
}


class Norm(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(size))
        self.beta = nn.Parameter(torch.zeros(size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.gamma.shape, self.gamma, self.beta, 1e-5)


class Attention(nn.Module):
    """Self attention with learned offsets for frames up to ``WINDOW`` apart, works on (batch, time, channels)."""

    def __init__(self, size: int, heads: int):
        super().__init__()
        self.heads, self.dim = heads, size // heads
        self.conv_q, self.conv_k, self.conv_v, self.conv_o = (nn.Conv1d(size, size, 1) for _ in range(4))
        self.emb_rel_k = nn.Parameter(torch.randn(1, 2 * WINDOW + 1, self.dim) * self.dim**-0.5)
        self.emb_rel_v = nn.Parameter(torch.randn(1, 2 * WINDOW + 1, self.dim) * self.dim**-0.5)

    def _split(self, conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return F.linear(x, conv.weight.squeeze(-1), conv.bias).view(b, t, self.heads, self.dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, hide: torch.Tensor, near: torch.Tensor, inside: torch.Tensor) -> torch.Tensor:
        b, t, size = x.shape
        q, k, v = (self._split(c, x) for c in (self.conv_q, self.conv_k, self.conv_v))
        q = q / math.sqrt(self.dim)
        # near[i, j] is the offset of frame i + j - WINDOW, only the diagonal band is ever touched
        band = torch.matmul(q, self.emb_rel_k[0].t()).masked_fill(~inside, 0.0)
        scores = torch.matmul(q, k.transpose(-2, -1))
        scores = scores.scatter_add(-1, near.expand(b, self.heads, t, -1), band.to(scores.dtype))
        att = torch.softmax(scores.float().masked_fill(hide, -1e4), dim=-1).to(v.dtype)
        out = torch.matmul(att, v)
        picked = att.gather(-1, near.expand(b, self.heads, t, -1)).masked_fill(~inside, 0.0)
        out = out + torch.matmul(picked, self.emb_rel_v[0].to(picked.dtype))
        return F.linear(out.transpose(1, 2).reshape(b, t, size), self.conv_o.weight.squeeze(-1), self.conv_o.bias)


class FeedForward(nn.Module):
    def __init__(self, size: int, inner: int, kernel: int):
        super().__init__()
        self.conv_1 = Conv(size, inner, kernel, padding=kernel // 2)
        self.conv_2 = Conv(inner, size, kernel, padding=kernel // 2)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.conv_2(torch.relu(self.conv_1(x * mask)) * mask) * mask


def as_sound(x: torch.Tensor) -> torch.Tensor:
    """(batch, time, channels) seen as sound, nothing moves in memory."""
    return x.transpose(1, 2).unsqueeze(2)


class Encoder(nn.Module):
    def __init__(self, size: int, inner: int, heads: int, layers: int, kernel: int):
        super().__init__()
        self.attn_layers = nn.ModuleList([Attention(size, heads) for _ in range(layers)])
        self.norm_layers_1 = nn.ModuleList([Norm(size) for _ in range(layers)])
        self.ffn_layers = nn.ModuleList([FeedForward(size, inner, kernel) for _ in range(layers)])
        self.norm_layers_2 = nn.ModuleList([Norm(size) for _ in range(layers)])

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        at = torch.arange(t, device=x.device)
        near = at[:, None] + torch.arange(-WINDOW, WINDOW + 1, device=x.device)
        inside = (near >= 0) & (near < t)
        near = near.clamp(0, t - 1)[None, None]
        hide = (mask.transpose(2, 3) * mask) == 0
        x = x * mask[:, 0].transpose(1, 2)
        for att, n1, ffn, n2 in zip(self.attn_layers, self.norm_layers_1, self.ffn_layers, self.norm_layers_2):
            x = n1(x + att(x, hide, near, inside))
            x = n2(x + ffn(as_sound(x), mask).squeeze(2).transpose(1, 2))
        return as_sound(x) * mask


class TextEncoder(nn.Module):
    def __init__(self, out: int, size: int, inner: int, heads: int, layers: int, kernel: int, phone: int):
        super().__init__()
        self.size = size
        self.emb_phone = nn.Linear(phone, size)
        self.emb_pitch = nn.Embedding(256, size)
        self.encoder = Encoder(size, inner, heads, layers, kernel)
        self.proj = Conv(size, out * 2, 1)

    def forward(self, phone: torch.Tensor, pitch: torch.Tensor, mask: torch.Tensor):
        x = F.leaky_relu((self.emb_phone(phone) + self.emb_pitch(pitch)) * math.sqrt(self.size), SLOPE)
        return (self.proj(self.encoder(x, mask)) * mask).chunk(2, 1)


class PosteriorEncoder(nn.Module):
    def __init__(self, inp: int, out: int, size: int, cond: int):
        super().__init__()
        self.pre = Conv(inp, size, 1)
        self.enc = WaveNet(size, 5, 16, cond)
        self.proj = Conv(size, out * 2, 1)

    def forward(self, spec: torch.Tensor, mask: torch.Tensor, g: torch.Tensor):
        m, logs = (self.proj(self.enc(self.pre(spec) * mask, mask, g)) * mask).float().chunk(2, 1)
        return (m + torch.randn_like(m) * torch.exp(logs)) * mask, m, logs


class Coupling(nn.Module):
    def __init__(self, channels: int, size: int, cond: int):
        super().__init__()
        self.half = channels // 2
        self.pre = Conv(self.half, size, 1)
        self.enc = WaveNet(size, 5, 3, cond)
        self.post = Conv(size, self.half, 1)
        nn.init.zeros_(self.post.weight)
        nn.init.zeros_(self.post.bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, g: torch.Tensor, reverse: bool):
        a, b = x.split(self.half, 1)
        m = self.post(self.enc(self.pre(a) * mask, mask, g)) * mask
        return torch.cat((a, (b - m) * mask if reverse else b * mask + m), 1)


class Flow(nn.Module):
    def __init__(self, channels: int, size: int, cond: int, count: int = 4):
        super().__init__()
        # odd places were flips without weights, the numbering of the files depends on them
        self.flows = nn.ModuleList([Coupling(channels, size, cond) if i % 2 == 0 else nn.Identity() for i in range(count * 2)])

    def forward(self, x: torch.Tensor, mask: torch.Tensor, g: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        steps = [f for f in self.flows if isinstance(f, Coupling)]
        for f in reversed(steps) if reverse else steps:
            x = f(x.flip(1), mask, g, True) if reverse else f(x, mask, g, False).flip(1)
        return x


class ResBlock(nn.Module):
    def __init__(self, size: int, kernel: int, dilations):
        super().__init__()
        self.convs1 = nn.ModuleList([NormedConv(size, size, kernel, padding=(kernel - 1) * d // 2, dilation=d) for d in dilations])
        self.convs2 = nn.ModuleList([NormedConv(size, size, kernel, padding=kernel // 2) for _ in dilations])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.convs1[0].quick:
            bent = F.leaky_relu(x, SLOPE)
            for a, b in zip(self.convs1, self.convs2):
                (k, *one), (_, *two) = a.quick, b.quick
                x, bent = Hop.apply(x, b.raw(Bend.apply(a.raw(bent), *one, k)), *two, k)
            return x
        for a, b in zip(self.convs1, self.convs2):
            x = x + b(F.leaky_relu(a(F.leaky_relu(x, SLOPE)), SLOPE))
        return x


class Source(nn.Module):
    """The sine that carries the pitch into the decoder."""

    def __init__(self, rate: int):
        super().__init__()
        self.rate = rate
        self.l_linear = nn.Linear(1, 1)

    @torch.no_grad()
    def sine(self, f0: torch.Tensor, hop: int) -> torch.Tensor:
        f0 = f0.float()
        step = (f0 / self.rate)[..., None] * torch.arange(1, hop + 1, device=f0.device, dtype=torch.float32)
        rest = torch.fmod(step[:, :-1, -1:] + 0.5, 1.0) - 0.5
        phase = step + F.pad(torch.fmod(rest.cumsum(1) + 0.5, 1.0) - 0.5, (0, 0, 1, 0))
        voiced = (f0 > 0.0).float()[..., None]
        noise = (voiced * 0.003 + (1.0 - voiced) * (0.1 / 3.0)) * torch.randn_like(phase)
        return (torch.sin(2.0 * math.pi * phase) * 0.1 * voiced + noise).flatten(1)[:, None, None]

    def forward(self, f0: torch.Tensor, hop: int) -> torch.Tensor:
        return torch.tanh(self.sine(f0, hop) * self.l_linear.weight + self.l_linear.bias)


class Decoder(nn.Module):
    def __init__(self, inp: int, rate: int, up, kernels, first: int, cond: int):
        super().__init__()
        self.hop = math.prod(up)
        self.m_source = Source(rate)
        self.conv_pre = Conv(inp, first, 7, padding=3)
        self.ups, self.noise_convs, self.resblocks = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i, (u, k) in enumerate(zip(up, kernels)):
            size, left = first // 2 ** (i + 1), math.prod(up[i + 1 :])
            self.ups.append(NormedUpsample(size * 2, size, k, u, (k - u) // 2))
            self.noise_convs.append(Conv(1, size, 1 if left == 1 else left * 2, left, 0 if left == 1 else left // 2))
            self.resblocks.extend(ResBlock(size, k2, (1, 3, 5)) for k2 in (3, 7, 11))
        self.conv_post = Conv(first // 2 ** len(up), 1, 7, padding=3, bias=False)
        self.cond = Conv(cond, first, 1)

    def forward(self, z: torch.Tensor, f0: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        source = self.m_source(f0, self.hop)
        x = self.conv_pre(z) + self.cond(g)
        for i, (up, noise) in enumerate(zip(self.ups, self.noise_convs)):
            x = up(F.leaky_relu(x, SLOPE)) + noise(source)
            x = (self.resblocks[3 * i](x) + self.resblocks[3 * i + 1](x) + self.resblocks[3 * i + 2](x)) / 3.0
        return torch.tanh(self.conv_post(F.leaky_relu(x)).float())[:, 0, 0]


class Synthesizer(nn.Module):
    def __init__(self, rate: int, speakers: int = 1, phone: int = 768):
        super().__init__()
        r = RATES[rate]
        self.rate, self.hop, self.segment = rate, r["hop"], r["segment"] // r["hop"]
        self.enc_p = TextEncoder(192, 192, 768, 2, 6, 3, phone)
        self.dec = Decoder(192, rate, r["up"], r["kernels"], 512, 256)
        self.enc_q = PosteriorEncoder(r["n_fft"] // 2 + 1, 192, 192, 256)
        self.flow = Flow(192, 192, 256)
        self.emb_g = nn.Embedding(speakers, 256)

    def forward(self, phone, pitch, f0, spec, mask, starts, sid):
        """One training pass, ``spec`` and ``mask`` are sound, ``starts`` says where each decoded piece begins."""
        g = self.emb_g(sid)[:, :, None, None]
        m_p, logs_p = self.enc_p(phone, pitch, mask)
        z, _, logs_q = self.enc_q(spec, mask, g)
        z_p = self.flow(z, mask, g)
        at = starts[:, None] + torch.arange(self.segment, device=z.device)
        cut = z.gather(3, at[:, None, None].expand(-1, z.shape[1], -1, -1)).contiguous(memory_format=torch.channels_last)
        return self.dec(cut, f0.gather(1, at), g), (z_p, logs_q, m_p, logs_p)

    def infer(self, phone, pitch, f0, mask, sid, noise: float = 0.66666):
        g = self.emb_g(sid)[:, :, None, None]
        m_p, logs_p = self.enc_p(phone, pitch, mask)
        z_p = (m_p + torch.exp(logs_p) * torch.randn_like(m_p) * noise) * mask
        return self.dec(self.flow(z_p, mask, g, reverse=True) * mask, f0, g)
