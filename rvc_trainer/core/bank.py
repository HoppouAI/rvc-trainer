"""Keeps the weights of many layers in a few big blocks, so they are normalized and cast together instead of one by one."""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from rvc_trainer.core.fused import Weigh
from rvc_trainer.core.layers import Conv, NormedConv, NormedUpsample, ready


class Bank:
    """The layers keep their own parameters, which become views into the blocks. ``leaves`` is what an optimizer should train."""

    def __init__(self, net: nn.Module):
        blocks: Dict[tuple, List[tuple]] = {}
        for name, m in net.named_modules():
            if not isinstance(m, (Conv, NormedConv, NormedUpsample)):
                continue
            if isinstance(m, Conv):
                blocks.setdefault(("plain", *m.weight.shape[1:]), []).append((m, name, "weight"))
            else:
                blocks.setdefault(("normed", *m.weight_v.shape[1:]), []).append((m, name, "weight_v"))
            if m.bias is not None:
                blocks.setdefault(("bias",), []).append((m, name, "bias"))
        # every leaf with the names of the parameters inside it, in order
        self.leaves: List[nn.Parameter] = []
        self.inside: List[List[str]] = []
        self.groups = []
        for (kind, *_), members in blocks.items():
            where = [f"{name}.{attr}" for _, name, attr in members]
            lead = self._join([getattr(m, attr) for m, _, attr in members], where)
            size = self._join([m.weight_g for m, _, _ in members], [f"{name}.weight_g" for _, name, _ in members]) if kind == "normed" else None
            self.groups.append((kind, [m for m, _, _ in members], lead, size, [getattr(m, attr).shape[0] for m, _, attr in members]))
        taken = {n for names in self.inside for n in names}
        for name, p in net.named_parameters():
            if name not in taken:
                self.leaves.append(p)
                self.inside.append([name])
        self.names = [n for n, _ in net.named_parameters()]

    def _join(self, params: List[nn.Parameter], names: List[str]) -> nn.Parameter:
        block = nn.Parameter(torch.cat([p.detach() for p in params]), requires_grad=params[0].requires_grad)
        for p, part in zip(params, block.detach().split([p.shape[0] for p in params])):
            p.data = part
        self.leaves.append(block)
        self.inside.append(names)
        return block

    def spread(self, quick=None) -> None:
        """Hands every layer its ready to use weight and bias until ``clear``, ``quick`` are the kernels if they can be used."""
        for kind, members, lead, size, counts in self.groups:
            if kind == "bias":
                dtype = torch.get_autocast_dtype(lead.device.type) if torch.is_autocast_enabled(lead.device.type) else lead.dtype
                for m, part in zip(members, lead.to(dtype).split(counts)):
                    m.ready_bias = part
                if quick:
                    # kernels add to this one themselves, everything else through autograd
                    lead.grad = torch.zeros_like(lead)
                    for m, value, total in zip(members, lead.detach().split(counts), lead.grad.split(counts)):
                        m.quick = quick, value, total
            else:
                if quick and size is not None:
                    whole = Weigh.apply(lead, size, quick)
                else:
                    whole = ready(lead if size is None else torch._weight_norm(lead, size, 0))
                for m, part in zip(members, whole.split(counts)):
                    m.ready_weight = part

    def clear(self) -> None:
        for _, members, *_ in self.groups:
            for m in members:
                m.ready_weight = m.ready_bias = m.quick = None

    def optimizer_state(self, optim: torch.optim.Optimizer) -> dict:
        """The state of the optimizer the way it looks without blocks."""
        out = {}
        for leaf, names in zip(self.leaves, self.inside):
            state = optim.state.get(leaf)
            if not state:
                continue
            counts = self._counts(leaf, names)
            parts = {k: v.split(counts) if torch.is_tensor(v) and v.dim() else [v] * len(names) for k, v in state.items()}
            for i, name in enumerate(names):
                out[self.names.index(name)] = {k: v[i].clone() if torch.is_tensor(v[i]) else v[i] for k, v in parts.items()}
        return {"state": out, "param_groups": [{"params": list(range(len(self.names)))}]}

    def load_optimizer_state(self, optim: torch.optim.Optimizer, saved: dict) -> None:
        state = saved["state"]
        for leaf, names in zip(self.leaves, self.inside):
            parts = [state.get(self.names.index(n)) for n in names]
            if any(p is None for p in parts):
                continue
            optim.state[leaf] = {
                k: torch.cat([p[k] for p in parts]).to(leaf) if v.dim() else v.to(leaf.device, torch.float32) for k, v in parts[0].items()
            }

    def _counts(self, leaf: torch.Tensor, names: List[str]) -> List[int]:
        if len(names) == 1:
            return [leaf.shape[0]]
        for kind, members, lead, size, counts in self.groups:
            if leaf is lead or leaf is size:
                return counts
        raise KeyError(names[0])
