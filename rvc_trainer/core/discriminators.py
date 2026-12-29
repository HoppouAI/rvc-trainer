"""The discriminators of RVC v2, every one of them can be run on its own."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from rvc_trainer.core.layers import SLOPE, NormedConv


class Judge(nn.Module):
    def fold(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def weights(self) -> List[torch.Tensor]:
        """The ready to use weights, worked out once and shared by the real and the made sound."""
        return [conv.weight() for conv in (*self.convs, self.conv_post)]

    def forward(self, x: torch.Tensor, weights: List[torch.Tensor]) -> List[torch.Tensor]:
        maps = []
        x = self.fold(x)
        for conv, weight in zip(self.convs, weights):
            x = F.leaky_relu(conv(x, weight), SLOPE)
            maps.append(x)
        maps.append(self.conv_post(x, weights[-1]))
        return maps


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
