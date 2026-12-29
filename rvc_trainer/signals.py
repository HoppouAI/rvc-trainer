"""What the trainer listens to while deciding if a voice still gets better.

Every check converts the same clips with the same noise, some the voice trains on and some it never sees."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch

Clip = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def hold_out(count: int, share: float = 0.1, least: int = 4, most: int = 24) -> Tuple[List[int], List[int]]:
    """Splits clip numbers into (train, held out), clips are in the order they were cut."""
    want = min(most, max(least, round(count * share)))
    blocks = 4 if count >= 100 else 2
    # a tiny voice needs every clip it has
    if want + 2 * blocks > count * 0.25:
        return list(range(count)), []
    held = set()
    for b in range(blocks):
        size = want // blocks + (b < want % blocks)
        start = (2 * b + 1) * count // (2 * blocks) - size // 2
        held.update(range(start, start + size))
    # neighbours share a bit of audio, so the ones next to a held out block are not used at all
    near = {i + d for i in held for d in (-1, 1)} - held
    return [i for i in range(count) if i not in held and i not in near], sorted(held)


@torch.no_grad()
def listen(net, judges, spectral, clips: Sequence[Clip], seed: int = 7) -> Dict[str, List[float]]:
    """Per clip distance to the recording, and how real the discriminators find the recording and the copy."""
    device = clips[0][0].device
    out: Dict[str, List[float]] = {"mel": [], "real": [], "fake": []}
    weights = [j.weights() for j in judges.discriminators]
    noise = torch.random.get_rng_state(), (torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
    torch.manual_seed(seed)
    try:
        for wave, phone, pitch, f0 in clips:
            n = phone.shape[0]
            mask = torch.ones(1, 1, 1, n, device=device)
            made = net.infer(phone[None], pitch[None], f0[None], mask, torch.zeros(1, dtype=torch.long, device=device)).float()
            real = wave[None, : n * net.hop]
            out["mel"].append((spectral.mel(made) - spectral.mel(real)).abs().mean())
            for key, sound in (("real", real), ("fake", made)):
                out[key].append(torch.stack([j(sound, w)[-1].float().mean() for j, w in zip(judges.discriminators, weights)]).mean())
    finally:
        torch.random.set_rng_state(noise[0])
        if noise[1] is not None:
            torch.cuda.set_rng_state(noise[1], device)
    return {k: torch.stack(v).tolist() for k, v in out.items()}


def memorizing(seen: Dict[str, List[float]], held: Dict[str, List[float]]) -> float:
    """0 when recordings it never saw look as real as the ones it trains on, 1 when they look as fake as its own copies."""
    mean = lambda v: sum(v) / len(v)
    gap = mean(seen["real"]) - mean(seen["fake"])
    return (mean(seen["real"]) - mean(held["real"])) / gap if gap > 1e-3 else 0.0
