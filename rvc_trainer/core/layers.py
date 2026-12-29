"""Convolutions over sound that stay in the memory layout the card works in.

Sound is (batch, channels, 1, time) with the channels last in memory, names and shapes of the weights match RVC files."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

SLOPE = 0.1


def ready(weight: torch.Tensor) -> torch.Tensor:
    """Casts a (.., .., kernel) or 4d weight to the running precision and layout in one copy."""
    if weight.dim() == 3:
        weight = weight.unsqueeze(2)
    dtype = torch.get_autocast_dtype(weight.device.type) if torch.is_autocast_enabled(weight.device.type) else weight.dtype
    return weight.to(dtype=dtype, memory_format=torch.channels_last)


class Conv(nn.Module):
    def __init__(self, inp: int, out: int, kernel: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = True):
        super().__init__()
        self.args = ((1, stride), (0, padding), (1, dilation))
        self.weight = nn.Parameter(torch.empty(out, inp, kernel))
        self.bias = nn.Parameter(torch.zeros(out)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, ready(self.weight), self.bias, *self.args)


class NormedConv(nn.Module):
    """``flat`` weights are stored as (out, in, kernel), the others keep the (out, in, kernel, 1) of a 2d conv."""

    def __init__(self, inp: int, out: int, kernel: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, flat: bool = True):
        super().__init__()
        self.args = ((1, stride), (0, padding), (1, dilation), groups) if flat else ((stride, 1), (padding, 0), (dilation, 1), groups)
        weight = torch.empty(out, inp // groups, kernel, *(() if flat else (1,))).normal_(0.0, 0.01)
        self.weight_g = nn.Parameter(weight.flatten(1).norm(dim=1).view(-1, *[1] * (weight.dim() - 1)))
        self.weight_v = nn.Parameter(weight)
        self.bias = nn.Parameter(torch.zeros(out))

    def weight(self) -> torch.Tensor:
        return ready(torch._weight_norm(self.weight_v, self.weight_g, 0))

    def forward(self, x: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        return F.conv2d(x, self.weight() if weight is None else weight, self.bias, *self.args)


class NormedUpsample(nn.Module):
    def __init__(self, inp: int, out: int, kernel: int, stride: int, padding: int):
        super().__init__()
        self.args = ((1, stride), (0, padding))
        weight = torch.empty(inp, out, kernel).normal_(0.0, 0.01)
        self.weight_g = nn.Parameter(weight.flatten(1).norm(dim=1).view(-1, 1, 1))
        self.weight_v = nn.Parameter(weight)
        self.bias = nn.Parameter(torch.zeros(out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv_transpose2d(x, ready(torch._weight_norm(self.weight_v, self.weight_g, 0)), self.bias, *self.args)


class WaveNet(nn.Module):
    def __init__(self, hidden: int, kernel: int, layers: int, cond: int):
        super().__init__()
        self.hidden = hidden
        self.cond_layer = NormedConv(cond, 2 * hidden * layers, 1)
        self.in_layers = nn.ModuleList([NormedConv(hidden, 2 * hidden, kernel, padding=kernel // 2) for _ in range(layers)])
        self.res_skip_layers = nn.ModuleList(
            [NormedConv(hidden, hidden if i == layers - 1 else 2 * hidden, 1) for i in range(layers)]
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        conds = self.cond_layer(g).split(2 * self.hidden, 1)
        total = None
        for conv, res_skip, cond in zip(self.in_layers, self.res_skip_layers, conds):
            a, b = (conv(x) + cond).chunk(2, 1)
            out = res_skip(torch.tanh(a) * torch.sigmoid(b))
            if out.shape[1] == self.hidden:
                total = total + out
            else:
                res, skip = out.chunk(2, 1)
                x = (x + res) * mask
                total = skip if total is None else total + skip
        return total * mask
