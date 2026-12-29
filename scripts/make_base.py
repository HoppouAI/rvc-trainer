"""Packs the G and D files of a pretrained RVC model into one gguf."""

from __future__ import annotations

import argparse
import os

import gguf
import torch

from rvc_trainer.bases import ARCH, LAYOUT
from rvc_trainer.core.discriminators import Discriminator
from rvc_trainer.core.synthesizer import Synthesizer
from rvc_trainer.core.weights import load_file


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("generator", "discriminator", "output"):
        p.add_argument(name)
    p.add_argument("--rate", type=int, required=True)
    for name in ("key", "name", "author", "license", "source"):
        p.add_argument(f"--{name}", required=True)
    a = p.parse_args()

    g, d = load_file(a.generator), load_file(a.discriminator)
    # shapes are checked against the real networks, a wrong rate fails here and not in the middle of a training
    Synthesizer(a.rate, g["emb_g.weight"].shape[0]).load_state_dict({k: v.float() for k, v in g.items()})
    Discriminator().load_state_dict({k: v.float() for k, v in d.items()})

    w = gguf.GGUFWriter(a.output + ".part", ARCH)
    w.add_name(a.name)
    w.add_author(a.author)
    w.add_license(a.license)
    w.add_source_url(a.source)
    w.add_description("Repacked for the Runo RVC trainer in half precision, optimizer state removed")
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    w.add_uint32("rvc.base.layout", LAYOUT)
    w.add_string("rvc.base.key", a.key)
    w.add_uint32("rvc.sample_rate", a.rate)
    for part, state in (("g", g), ("d", d)):
        for name, value in state.items():
            half = value.half().contiguous()
            if not torch.isfinite(half).all():
                raise SystemExit(f"{name} does not fit half precision")
            w.add_tensor(f"{part}.{name}", half.numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(a.output + ".part", a.output)
    print(a.output, os.path.getsize(a.output))


if __name__ == "__main__":
    main()
