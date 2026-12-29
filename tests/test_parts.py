import numpy as np
import pytest
import torch

from rvc_trainer.bandwidth import choose, highest_rate
from rvc_trainer.prepare import pieces, pitch_steps


def noise(seconds, rate):
    return np.random.default_rng(1).normal(0, 0.1, int(seconds * rate)).astype(np.float32)


def test_pieces_cover_everything_with_a_small_overlap():
    cut = pieces(noise(10, 32000), 32000)
    assert cut[0][0] == 0 and cut[-1][1] == 320000
    assert all(b[0] <= a[1] for a, b in zip(cut, cut[1:]))
    assert max(b - a for a, b in cut) <= 3 * 32000


def test_silence_is_dropped():
    assert pieces(np.zeros(320000, np.float32), 32000) == []


def test_pitch_scale():
    steps = pitch_steps(np.array([0.0, 50.0, 1100.0, 5000.0]))
    assert steps.min() == 1 and steps.max() == 255 and steps[0] == 1


def test_rate_follows_the_recording():
    full, low = highest_rate(noise(5, 48000), 48000), highest_rate(noise(5, 24000), 24000)
    assert choose([(full, 5.0)], [32000, 40000, 48000]) == 48000
    assert choose([(low, 5.0)], [32000, 40000, 48000]) == 32000
    assert choose([(full, 5.0)], [32000, 40000]) == 40000


def _small_nets():
    from rvc_trainer.core.discriminators import Discriminator
    from rvc_trainer.core.synthesizer import Synthesizer

    torch.manual_seed(0)
    return Synthesizer(40000), Discriminator()


def test_bank_keeps_every_weight_and_the_optimizer_state():
    from rvc_trainer.core.bank import Bank

    _, net = _small_nets()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    plain = torch.optim.AdamW(net.parameters(), 1e-3)
    for i, p in enumerate(net.parameters()):
        plain.state[p] = {"step": torch.tensor(5.0), "exp_avg": torch.full_like(p, i), "exp_avg_sq": torch.full_like(p, i + 0.5)}
    saved = plain.state_dict()
    bank = Bank(net)
    assert all(torch.equal(v, net.state_dict()[k]) for k, v in before.items())
    assert sum(p.numel() for p in bank.leaves) == sum(p.numel() for p in before.values())
    optim = torch.optim.AdamW(bank.leaves, 1e-3)
    bank.load_optimizer_state(optim, saved)
    again = bank.optimizer_state(optim)["state"]
    assert again.keys() == saved["state"].keys()
    assert all(torch.equal(again[i][k], saved["state"][i][k]) for i in again for k in again[i])
    with torch.no_grad():
        bank.leaves[0].add_(1.0)
    assert torch.allclose(dict(net.named_parameters())[bank.inside[0][0]], before[bank.inside[0][0]] + 1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card")
def test_kernels_match_the_plain_path():
    from rvc_trainer.core.bank import Bank
    from rvc_trainer.core.fused import kernels

    quick = kernels(0)
    assert quick, "the kernels did not compile"
    net, _ = _small_nets()
    net, results = net.cuda(), []
    bank = Bank(net)
    z = torch.randn(2, 192, 1, 32, device="cuda").contiguous(memory_format=torch.channels_last)
    sid, f0 = torch.zeros(2, dtype=torch.long, device="cuda"), torch.full((2, 32), 200.0, device="cuda")
    mask = torch.ones(2, 1, 1, 32, device="cuda")
    for k in (None, quick):
        for p in bank.leaves:
            p.grad = None
        torch.cuda.manual_seed(1)
        with torch.autocast("cuda", torch.float16):
            bank.spread(k)
            g = net.emb_g(sid)[:, :, None, None]
            made = net.dec(net.flow(z, mask, g), f0, g)
            bank.clear()
        (made.square().mean() * 1024.0).backward()
        results.append((made.detach(), [p.grad.clone() for p in bank.leaves if p.grad is not None]))
    (a, ga), (b, gb) = results
    assert (a - b).abs().max() < 0.02 * a.abs().max()
    far = [(x - y).norm() / x.norm() for x, y in zip(ga, gb) if x.norm() > 1e-3]
    assert len(ga) == len(gb) and max(far) < 0.05, max(far)
