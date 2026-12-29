"""Reads base models and voices from RVC and Applio, old and new weight norm names both work."""

from __future__ import annotations

from typing import Dict

import torch

from rvc_trainer.core.discriminators import Discriminator
from rvc_trainer.core.synthesizer import Synthesizer


def plain_names(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for name, value in state.items():
        name = name.replace(".parametrizations.weight.original0", ".weight_g").replace(".parametrizations.weight.original1", ".weight_v")
        out[name.removeprefix("module.")] = value
    return out


def load_file(path: str) -> Dict[str, torch.Tensor]:
    found = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return plain_names(found.get("model", found))


def load_generator(path: str, rate: int, speakers: int = 1) -> Synthesizer:
    state = {k: v.float() for k, v in load_file(path).items()}
    net = Synthesizer(rate, speakers, state["enc_p.emb_phone.weight"].shape[1])
    voices = state["emb_g.weight"]
    state["emb_g.weight"] = voices[:speakers] if len(voices) >= speakers else voices.mean(0, keepdim=True).repeat(speakers, 1)
    net.load_state_dict(state)
    return net


def load_discriminator(path: str) -> Discriminator:
    net = Discriminator()
    net.load_state_dict({k: v.float() for k, v in load_file(path).items()})
    return net
