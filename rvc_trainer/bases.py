"""Pretrained models a voice can start from, one gguf holds the generator and the discriminator of one sample rate."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, NamedTuple, Tuple

import gguf
import torch

from rvc_trainer.core.discriminators import Discriminator
from rvc_trainer.core.synthesizer import RATES, Synthesizer

ARCH = "rvc-base"
LAYOUT = 1


class Base(NamedTuple):
    key: str
    name: str
    rate: int
    author: str
    license: str
    source: str
    path: str


def _text(reader: gguf.GGUFReader, key: str) -> str:
    field = reader.get_field(key)
    return str(field.contents()) if field else ""


def _describe(reader: gguf.GGUFReader, path: Path) -> Base:
    if _text(reader, "general.architecture") != ARCH:
        raise ValueError(f"{path.name} is not a pretrained RVC model")
    if int(_text(reader, "rvc.base.layout") or 0) != LAYOUT:
        raise ValueError(f"{path.name} was made for another version of the trainer")
    rate = int(_text(reader, "rvc.sample_rate"))
    if rate not in RATES:
        raise ValueError(f"{path.name} uses a sample rate this trainer does not know ({rate})")
    return Base(_text(reader, "rvc.base.key"), _text(reader, "general.name"), rate, _text(reader, "general.author"),
                _text(reader, "general.license"), _text(reader, "general.source.url"), str(path))


def installed(folder: str) -> List[Base]:
    """Every usable pretrained model in a folder, broken files are left out."""
    found = []
    for path in sorted(Path(folder).glob("*.gguf")):
        try:
            found.append(_describe(gguf.GGUFReader(str(path)), path))
        except Exception:
            continue
    return found


def load(path: str) -> Tuple[Base, Synthesizer, Discriminator]:
    reader = gguf.GGUFReader(path)
    base = _describe(reader, Path(path))
    parts: Dict[str, Dict[str, torch.Tensor]] = {"g": {}, "d": {}}
    for tensor in reader.tensors:
        part, _, name = tensor.name.partition(".")
        parts[part][name] = torch.from_numpy(tensor.data.astype("float32"))
    voices = parts["g"]["emb_g.weight"]
    # a new voice is speaker 0, the others were only there for the pretraining
    parts["g"]["emb_g.weight"] = voices[:1].clone()
    net_g, net_d = Synthesizer(base.rate), Discriminator()
    net_g.load_state_dict(parts["g"])
    net_d.load_state_dict(parts["d"])
    return base, net_g, net_d
