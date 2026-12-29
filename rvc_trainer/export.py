"""Saves a voice as the small ``.pth`` every RVC app opens."""

from __future__ import annotations

import datetime
import hashlib
import os
from typing import Dict

import torch

from rvc_trainer.core.synthesizer import RATES


def voice_file(state: Dict[str, torch.Tensor], rate: int, name: str, step: int, epoch: int, seconds: float) -> dict:
    r = RATES[rate]
    config = [r["n_fft"] // 2 + 1, 32, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11], [[1, 3, 5]] * 3,
              list(r["up"]), 512, list(r["kernels"]), state["emb_g.weight"].shape[0], 256, rate]
    # enc_q only exists for training
    weight = {k: v.detach().half().cpu().contiguous().clone() for k, v in state.items() if not k.startswith("enc_q.")}
    broken = [k for k, v in weight.items() if not torch.isfinite(v).all()]
    if broken:
        raise ValueError(f"the voice has broken weights ({broken[0]}), it was not saved")
    whole = int(seconds)
    return {
        "weight": weight, "config": config, "epoch": epoch, "step": step, "sr": rate, "f0": True, "version": "v2",
        "creation_date": datetime.datetime.now().isoformat(),
        "model_hash": hashlib.sha256(f"{name}-{epoch}-{step}-{rate}-v2-{config}".encode()).hexdigest(),
        "dataset_length": f"{whole // 3600:02}:{whole // 60 % 60:02}:{whole % 60:02}",
        "model_name": name, "embedder_model": "contentvec", "speakers_id": config[15], "vocoder": "HiFi-GAN",
    }


def save_voice(path: str, voice: dict) -> None:
    """Writes next to the target first, a stop halfway never leaves a half written voice."""
    part = f"{path}.part"
    torch.save(voice, part)
    os.replace(part, path)
