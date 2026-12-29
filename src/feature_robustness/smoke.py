"""Offline end-to-end check with tiny synthetic inputs; no pretrained downloads."""
import torch
from torch import nn

from src.models.dinov2 import DinoV2Robustifier
from .attacks import Attack, a4_suite
from .evaluate import evaluate
from .protocol import FeatureModel
from .report import report


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(8, 2, batch_first=True)
        self.norm = nn.LayerNorm(8)

    def forward(self, x):
        z = self.norm(x)
        return x + self.attention(z, z, z, need_weights=False)[0]


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Conv2d(3, 8, 2, 2)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 8))
        self.register_tokens = None
        self.blocks = nn.ModuleList([TinyBlock(), TinyBlock()])
        self.norm = nn.LayerNorm(8)

    def patch_embed(self, x):
        return self.embed(x).flatten(2).transpose(1, 2)

    def interpolate_pos_encoding(self, x, w, h):
        return torch.zeros_like(x)


class TinyE1(torch.utils.data.Dataset):
    provenance = {"synthetic": True, "note": "Not ImageNet; smoke test only"}

    def __init__(self):
        self.images = torch.rand(2, 3, 4, 4, generator=torch.Generator().manual_seed(10))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.images[i], i + 1


def tiny_model():
    wrapper = DinoV2Robustifier("dinov2_vitb14", n_rtokens=10, enable_robust=True,
                               backbone=TinyBackbone())
    return FeatureModel(wrapper).eval()


def smoke(output, task):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = tiny_model()
            # Exercise the same checkpointed backward path needed by G/H.
            model.wrapper.gradient_checkpointing = True
            tokens = {s: torch.randn_like(model.wrapper.rtokens) * .01 for s in (0, 1, 2)}
            attacks = ([Attack("pgd30x1", steps=3)] if task == "a2" else
                       [Attack(a.name, a.algorithm, steps=3, restarts=min(a.restarts, 2),
                               epsilon=a.epsilon, alpha=a.alpha) for a in a4_suite()])
            metadata = evaluate(model, tokens, TinyE1(), output / task / "dinov2_vitb14",
                                attacks, task=task, batch_size=1,
                                provenance={"synthetic": True}, official=False)
            report(output, task)
            print("Offline smoke passed. Synthetic data only; no A1 training or full experiments.")
            return metadata
    finally:
        torch.set_num_threads(previous_threads)
