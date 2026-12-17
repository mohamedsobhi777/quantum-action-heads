import torch

from qah.flow import euler_sample
from qah.nets import EMB_DIM, ObsEncoder, count_params, match_hidden_width, mlp


def test_match_hidden_width():
    assert match_hidden_width(292, 13, 2, 4) == 10
    assert count_params(mlp(13, 10, 2, 4)) == 294


def test_encoder_bounded():
    enc = ObsEncoder()
    out = enc(torch.randn(5, 2) * 100)
    assert out.shape == (5, EMB_DIM)
    assert out.abs().max() <= 1.0
    assert count_params(enc) == 360


def test_euler_constant_velocity():
    a0 = torch.randn(3, 4)
    c = torch.tensor([1.0, -2.0, 0.5, 0.0])
    for n in (1, 2, 4, 8):
        out = euler_sample(lambda a, t: c.expand_as(a), a0, n)
        assert torch.allclose(out, a0 + c)


def test_euler_passes_flow_time():
    seen = []

    def velocity(a, t):
        seen.append(t.flatten()[0].item())
        return torch.zeros_like(a)

    euler_sample(velocity, torch.zeros(2, 4), 4)
    assert seen == [0.0, 0.25, 0.5, 0.75]
