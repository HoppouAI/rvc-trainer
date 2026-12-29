"""The discriminators of RVC v2, every one of them can be run on its own."""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from rvc_trainer.core.fused import Bend, packed
from rvc_trainer.core.layers import SLOPE, NormedConv


class Judge(nn.Module):
    def fold(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def weights(self) -> List[torch.Tensor]:
        """The ready to use weights, worked out once and shared by the real and the made sound."""
        return [conv.weight() for conv in (*self.convs, self.conv_post)]

    def forward(self, x: torch.Tensor, weights: List[torch.Tensor]) -> List[torch.Tensor]:
        return self.maps(self.fold(x), weights)

    def maps(self, x: torch.Tensor, weights: Optional[List[torch.Tensor]] = None) -> List[torch.Tensor]:
        """What every layer makes of already folded sound."""
        maps, weights = [], weights or [None] * (len(self.convs) + 1)
        for conv, weight in zip(self.convs, weights):
            if conv.quick:
                k, *bias = conv.quick
                x = Bend.apply(conv.raw(x), *bias, k)
            else:
                x = F.leaky_relu(conv(x, weight), SLOPE)
            maps.append(x)
        maps.append(self.conv_post(x, weights[-1]))
        return maps

    @torch.no_grad()
    def pull(self, heard: torch.Tensor, maps: List[torch.Tensor], half: int, scale: torch.Tensor):
        """Works back to the made sound, the first ``half`` of the batch, without touching the real one. Also says how well it passed and how far its maps are off."""
        convs = [*self.convs, self.conv_post]
        off = torch.zeros((), device=heard.device)
        grad = fooled = None
        for i in reversed(range(len(convs))):
            made, real = maps[i][:half].detach(), maps[i][half:].detach()
            one = 2.0 / made.numel()
            if grad is None:
                miss = made.float() - 1.0
                fooled = miss.square().mean()
                grad = (miss * (one * scale)).to(made.dtype)
            bent = i < len(convs) - 1
            if convs[i].quick:
                out = torch.empty_like(made)
                convs[i].quick[0].run("pull", made, packed(grad), made, real, scale, off, out, one, int(bent))
                grad = out
            else:
                gap = made - real
                off = off + torch.linalg.vector_norm(gap, 1, dtype=torch.float32) * one
                grad = torch.addcmul(grad, gap.sign_(), (one * scale).to(made.dtype))
                if bent:
                    grad = torch.ops.aten.leaky_relu_backward(grad, made, SLOPE, True)
            grad = convs[i].back(grad, maps[i - 1][:half].detach() if i else heard[:half])
        return grad, fooled, off


class ScaleJudge(Judge):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([
            NormedConv(1, 16, 15, 1, 7),
            NormedConv(16, 64, 41, 4, 20, groups=4),
            NormedConv(64, 256, 41, 4, 20, groups=16),
            NormedConv(256, 1024, 41, 4, 20, groups=64),
            NormedConv(1024, 1024, 41, 4, 20, groups=256),
            NormedConv(1024, 1024, 5, 1, 2),
        ])
        self.conv_post = NormedConv(1024, 1, 3, 1, 1)

    def fold(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, None, None]


class PeriodJudge(Judge):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        sizes = [1, 32, 128, 512, 1024, 1024]
        self.convs = nn.ModuleList([NormedConv(sizes[i], sizes[i + 1], 5, 3 if i < 4 else 1, 2, flat=False) for i in range(5)])
        self.conv_post = NormedConv(1024, 1, 3, 1, 1, flat=False)

    def fold(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] % self.period:
            x = F.pad(x[:, None], (0, self.period - x.shape[1] % self.period), "reflect")[:, 0]
        return x.view(x.shape[0], 1, -1, self.period)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([ScaleJudge(), *(PeriodJudge(p) for p in (2, 3, 5, 7, 11, 17, 23, 37))])
