import numpy as np
import pytest
import torch
from torch import nn

from src.downstream.attacks import pgd_ce, token_gradient_norm
from src.downstream.data import dataset_miou, image_miou, intersect_union
from src.downstream.__main__ import surrogate_seed, variants_of


class Toy(nn.Module):
    """[0,1] pixels -> logits; tokens (1, k, 3) shift the logits when used."""

    def __init__(self, use_tokens=True):
        super().__init__()
        torch.manual_seed(0)
        self.linear = nn.Linear(3 * 4 * 4, 5)
        self.tokens, self.use_tokens = None, use_tokens

    def forward(self, x):
        out = self.linear(x.flatten(1))
        if self.tokens is not None and self.use_tokens:
            out = out + self.tokens.sum() * torch.arange(5.0)
        return out


def test_pgd_stays_in_ball_and_increases_loss():
    model = Toy().requires_grad_(False)
    x, y = torch.rand(8, 3, 4, 4), torch.randint(0, 5, (8,))
    gen = torch.Generator().manual_seed(0)
    adv, log = pgd_ce(model, x, y, eps=8 / 255, alpha=1 / 255, steps=30, generator=gen)
    assert (adv - x).abs().max() <= 8 / 255 + 1e-6
    assert adv.min() >= 0 and adv.max() <= 1
    assert len(log["loss"]) == 30 and log["loss"][-1] > log["loss"][0]
    assert not log["token_grad_norm"]


def test_pgd_is_deterministic_given_generator():
    model = Toy().requires_grad_(False)
    x, y = torch.rand(2, 3, 4, 4), torch.randint(0, 5, (2,))
    a, _ = pgd_ce(model, x, y, steps=3, generator=torch.Generator().manual_seed(1))
    b, _ = pgd_ce(model, x, y, steps=3, generator=torch.Generator().manual_seed(1))
    assert torch.equal(a, b)


def test_token_gradient_is_checked_and_model_restored():
    model = Toy().requires_grad_(False)
    x, y = torch.rand(2, 3, 4, 4), torch.randint(0, 5, (2,))
    tokens = torch.randn(1, 2, 3)
    _, log = pgd_ce(model, x, y, steps=2, tokens=tokens)
    assert len(log["token_grad_norm"]) == 2 and min(log["token_grad_norm"]) > 0
    assert model.tokens is None
    model.tokens = tokens
    assert token_gradient_norm(model, x, y)[0] > 0
    with pytest.raises(RuntimeError, match="Token gradient"):
        pgd_ce(Toy(use_tokens=False).requires_grad_(False), x, y, steps=1, tokens=tokens)


def test_segmentation_loss_ignores_255():
    model = nn.Conv2d(3, 4, 1).requires_grad_(False)
    model.tokens = None
    x = torch.rand(1, 3, 6, 6)
    y = torch.full((1, 6, 6), 255)
    adv, log = pgd_ce(model, x, y, steps=2, ignore_index=255)
    assert log["loss"] == [0.0, 0.0]


def test_miou_matches_bruteforce():
    rng = np.random.default_rng(0)
    pred = torch.from_numpy(rng.integers(0, 4, (3, 10, 10)))
    label = torch.from_numpy(rng.integers(0, 4, (3, 10, 10)))
    label[0, :2] = 255
    stats = intersect_union(pred, label, num_classes=4)
    p, l = pred.numpy(), label.numpy()
    ious = []
    for c in range(4):
        valid = l != 255
        inter = ((p == c) & (l == c) & valid).sum()
        union = (((p == c) | (l == c)) & valid).sum()
        ious.append(inter / union)
    assert dataset_miou(stats) == pytest.approx(np.mean(ious) * 100)
    assert image_miou(stats).shape == (3,)


def test_t2_pairing_and_variants():
    assert [surrogate_seed(s) for s in (0, 1, 2)] == [1, 2, 0]
    assert variants_of("na", [0, 1, 2]) == ["undefended", "rt_seed0", "rt_seed1", "rt_seed2"]
    assert variants_of("adaptive", [0]) == ["rt_seed0"]
