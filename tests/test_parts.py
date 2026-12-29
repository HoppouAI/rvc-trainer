import numpy as np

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
