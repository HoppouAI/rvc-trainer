"""Writes the ``.index`` next to a voice, a plain list of speech features every RVC app can search."""

from __future__ import annotations

import os
import struct

import numpy as np
import torch

MOST = 60000


@torch.no_grad()
def thin_out(features: np.ndarray, count: int, device: str, seed: int, rounds: int = 12) -> np.ndarray:
    """Averages neighbours together until ``count`` are left (k-means)."""
    pick = np.random.default_rng(seed).permutation(len(features))[:count]
    x = torch.from_numpy(features).to(device)
    centers = x[torch.from_numpy(pick).to(device)]
    for _ in range(rounds):
        near = torch.cat([torch.cdist(part, centers).argmin(1) for part in x.split(8192)])
        total = torch.zeros_like(centers).index_add_(0, near, x)
        size = torch.bincount(near, minlength=count).unsqueeze(1)
        centers = torch.where(size > 0, total / size.clamp(min=1), centers)
    return centers.cpu().numpy()


def write_index(path: str, features: np.ndarray, device: str, seed: int = 0) -> int:
    if len(features) > MOST:
        features = thin_out(features, MOST, device, seed)
    data = np.ascontiguousarray(features, dtype="<f4")
    count, width = data.shape
    with open(path + ".part", "wb") as f:
        # faiss IndexFlatL2: name, width, count, two unused numbers, trained, metric, then the values
        f.write(b"IxF2" + struct.pack("<iqqq?i", width, count, 1 << 20, 1 << 20, True, 1) + struct.pack("<Q", data.size))
        data.tofile(f)
    os.replace(path + ".part", path)
    return count
