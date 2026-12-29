"""ContentVec, the content encoder of RVC (a base HuBERT), written out so transformers is not needed."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KERNELS, STRIDES = (10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2)
HEADS, LAYERS, WIDTH = 12, 12, 768


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.ModuleList(nn.Linear(WIDTH, WIDTH) for _ in range(3))
        self.out = nn.Linear(WIDTH, WIDTH)
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.up, self.down = nn.Linear(WIDTH, 4 * WIDTH), nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (f(x).view(b, t, HEADS, -1).transpose(1, 2) for f in self.qkv)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, WIDTH)
        x = self.norm1(x + self.out(a))
        return self.norm2(x + self.down(F.gelu(self.up(x))))


class ContentEncoder(nn.Module):
    """16 kHz audio in, 768 features at 50 Hz out."""

    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv1d(1 if i == 0 else 512, 512, k, s, bias=False) for i, (k, s) in enumerate(zip(KERNELS, STRIDES))
        )
        self.conv_norm = nn.GroupNorm(512, 512)
        self.feat_norm, self.proj = nn.LayerNorm(512), nn.Linear(512, WIDTH)
        self.pos = nn.Conv1d(WIDTH, WIDTH, 128, padding=64, groups=16)
        self.norm = nn.LayerNorm(WIDTH)
        self.layers = nn.ModuleList(Layer() for _ in range(LAYERS))

    def forward(self, wav):
        x = wav.unsqueeze(1)
        for i, conv in enumerate(self.convs):
            x = conv(x)
            x = F.gelu(self.conv_norm(x) if i == 0 else x)
        x = self.proj(self.feat_norm(x.transpose(1, 2)))
        x = self.norm(x + F.gelu(self.pos(x.transpose(1, 2))[..., :-1]).transpose(1, 2))
        for layer in self.layers:
            x = layer(x)
        return x

    @classmethod
    def load(cls, path: str) -> "ContentEncoder":
        sd = torch.load(path, map_location="cpu", weights_only=True)
        new = {}
        for i in range(len(KERNELS)):
            new[f"convs.{i}.weight"] = sd[f"feature_extractor.conv_layers.{i}.conv.weight"]
        pos = "encoder.pos_conv_embed.conv."
        g = sd.get(pos + "weight_g", sd.get(pos + "parametrizations.weight.original0"))
        v = sd.get(pos + "weight_v", sd.get(pos + "parametrizations.weight.original1"))
        new["pos.weight"] = g * v / v.pow(2).sum((0, 1), keepdim=True).sqrt()
        new["pos.bias"] = sd[pos + "bias"]
        pairs = [
            ("feature_extractor.conv_layers.0.layer_norm", "conv_norm"),
            ("feature_projection.layer_norm", "feat_norm"),
            ("feature_projection.projection", "proj"),
            ("encoder.layer_norm", "norm"),
        ]
        names = {
            "attention.q_proj": "qkv.0", "attention.k_proj": "qkv.1", "attention.v_proj": "qkv.2",
            "attention.out_proj": "out", "layer_norm": "norm1", "final_layer_norm": "norm2",
            "feed_forward.intermediate_dense": "up", "feed_forward.output_dense": "down",
        }
        pairs += [(f"encoder.layers.{i}.{a}", f"layers.{i}.{b}") for i in range(LAYERS) for a, b in names.items()]
        for a, b in pairs:
            new[b + ".weight"], new[b + ".bias"] = sd[a + ".weight"], sd[a + ".bias"]
        model = cls()
        model.load_state_dict(new)
        return model.eval().requires_grad_(False)

    @torch.inference_mode()
    def extract(self, wav_16k: np.ndarray, half: bool) -> np.ndarray:
        device = self.norm.weight.device
        x = torch.from_numpy(wav_16k).to(device).unsqueeze(0)
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=half):
            return self(x)[0].float().cpu().numpy()
