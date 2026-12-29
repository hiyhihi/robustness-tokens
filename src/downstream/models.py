"""Frozen backbone + optional Robustness Tokens + official task head, on [0, 1] pixels.

The token tensor is an explicit argument, so one backbone instance serves the
undefended model, the defended model (own seed) and the gray-box surrogate
(other seed). Tokens are appended at the END of the sequence, exactly as in A1
(models/dinov2.py, models/deit3.py); registers and tokens are dropped from the
output.
"""
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD

ASSETS = Path(os.environ.get("A3_ASSETS", "data/downstream"))
CLS_MODELS = ["dinov2_vits14", "dinov2_vits14_reg", "dinov2_vitb14", "dinov2_vitb14_reg",
              "dinov2_vitl14", "dinov2_vitl14_reg", "deit3_base_patch16_224", "deit3_large_patch16_224"]
SEG_MODELS = ["dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14"]  # +reg: no official ADE20K head


def head_stem(name):
    """dinov2_vitb14_reg -> dinov2_vitb14_reg4 (official file naming)."""
    return name[:-4] + "_reg4" if name.endswith("_reg") else name


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def official_head(name, suffix, assets):
    """Fetch an official DINOv2 head on demand and check the original file digest."""
    filename = f"{head_stem(name)}_{suffix}_head.pth"
    hashes = json.loads(Path(__file__).with_name("heads.json").read_text(encoding="utf-8"))
    expected = hashes[filename]
    path = Path(assets) / "heads" / filename
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://dl.fbaipublicfiles.com/dinov2/{name.removesuffix('_reg')}/{filename}"
        torch.hub.download_url_to_file(url, str(path), hash_prefix=expected)
    if sha256(path) != expected:
        raise ValueError(f"Unexpected DINOv2 head checksum: {path}")
    return path


class Normalize(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def backbone_outputs(wrapper, x, tokens=None, n_last=1):
    """[(cls, patches)] for the last ``n_last`` blocks, after the final norm.

    ``x`` is normalized. ``tokens`` is (1, kappa, D) or None. Equivalent to the
    official ``get_intermediate_layers(..., norm=True, return_class_token=True)``
    when tokens is None, and to the A1 wrapper output when n_last == 1.
    """
    family = "deit3" if wrapper.model_name.startswith("deit3") else "dinov2"
    m = wrapper.model
    b = x.shape[0]
    if family == "dinov2":
        _, _, w, h = x.shape
        z = m.patch_embed(x)
        z = torch.cat((m.cls_token.expand(b, -1, -1), z), dim=1)
        z = z + m.interpolate_pos_encoding(z, w, h)
        reg = m.num_register_tokens if m.register_tokens is not None else 0
        if reg:
            z = torch.cat((z[:, :1], m.register_tokens.expand(b, -1, -1), z[:, 1:]), dim=1)
    else:
        if n_last != 1:
            raise ValueError("DeiT-III head uses the last block only")
        z = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(x))))
        reg = 0
    kappa = 0
    if tokens is not None:
        kappa = tokens.shape[1]
        z = torch.cat((z, tokens.expand(b, -1, -1)), dim=1)
    take = range(len(m.blocks) - n_last, len(m.blocks))
    outputs = []
    for i, block in enumerate(m.blocks):
        z = block(z)
        if i in take:
            outputs.append(z)
    result = []
    for out in outputs:
        out = m.norm(out)
        end = out.shape[1] - kappa
        result.append((out[:, 0], out[:, 1 + reg:end]))
    return result


class DinoClsHead(nn.Module):
    """Official DINOv2 linear probe (hub ``*_lc``): layers=1 or layers=4."""

    def __init__(self, name, layers=4, assets=ASSETS):
        super().__init__()
        suffix = "linear4" if layers == 4 else "linear"
        self.path = official_head(name, suffix, assets)
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        self.linear = nn.Linear(state["weight"].shape[1], state["weight"].shape[0])
        self.linear.load_state_dict(state)
        self.layers = layers

    def forward(self, outputs, size=None):
        if self.layers == 1:
            cls, patches = outputs[-1]
            features = torch.cat([cls, patches.mean(1)], dim=1)
        else:
            features = torch.cat([c for c, _ in outputs] + [outputs[-1][1].mean(1)], dim=1)
        return self.linear(features)


class DeitClsHead(nn.Module):
    """Original supervised DeiT-III head (timm forward_head, global_pool='token')."""

    def __init__(self, wrapper):
        super().__init__()
        self.fc_norm, self.head = wrapper.model.fc_norm, wrapper.model.head
        self.path = None

    def forward(self, outputs, size=None):
        return self.head(self.fc_norm(outputs[-1][0]))


class SegHead(nn.Module):
    """Official DINOv2 ADE20K linear head: BNHead on the last block (final norm), 1x1 conv."""

    def __init__(self, name, assets=ASSETS, patch=14):
        super().__init__()
        self.path = official_head(name, "ade20k_linear", assets)
        state = torch.load(self.path, map_location="cpu", weights_only=False)["state_dict"]
        dim = state["decode_head.bn.weight"].shape[0]
        self.bn = nn.BatchNorm2d(dim)
        self.conv_seg = nn.Conv2d(dim, state["decode_head.conv_seg.weight"].shape[0], 1)
        self.load_state_dict({k.replace("decode_head.", ""): v for k, v in state.items()})
        self.patch = patch

    def forward(self, outputs, size):
        patches = outputs[-1][1]
        b, n, d = patches.shape
        h, w = size[0] // self.patch, size[1] // self.patch
        if h * w != n:
            raise ValueError(f"Expected {h}x{w} patches, got {n}")
        grid = patches.reshape(b, h, w, d).permute(0, 3, 1, 2)
        logits = self.conv_seg(self.bn(grid))
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


class TaskModel(nn.Module):
    """[0,1] pixels -> logits; ``tokens`` may be swapped (None = undefended)."""

    def __init__(self, wrapper, head, n_last=1):
        super().__init__()
        self.wrapper, self.head, self.n_last = wrapper, head, n_last
        self.normalize = Normalize()
        self.tokens = None

    def forward(self, x):
        outputs = backbone_outputs(self.wrapper, self.normalize(x), self.tokens, self.n_last)
        return self.head(outputs, x.shape[-2:])


def build(name, task, device, cls_layers=4, assets=ASSETS):
    from src.models.utils import get_model
    wrapper = get_model(name=name, n_rtokens=0).to(device).eval()
    wrapper.requires_grad_(False)
    if task == "seg":
        if name not in SEG_MODELS:
            raise ValueError(f"No official ADE20K head for {name}")
        head, n_last = SegHead(name, assets), 1
    elif name.startswith("deit3"):
        head, n_last = DeitClsHead(wrapper), 1
    else:
        head, n_last = DinoClsHead(name, cls_layers, assets), cls_layers
    model = TaskModel(wrapper, head, n_last).to(device).eval()
    model.requires_grad_(False)
    return model


def load_tokens(a1_output, name, seed, device, kappa=10):
    """Final A1 tokens, with the same integrity checks as src.common.load_trained."""
    from src.common import PROTOCOL, digest, read_json, run_dir
    from src.attacks.features import training_protocol_matches
    folder = run_dir(a1_output, name, seed, kappa)
    meta = read_json(folder / "metadata.json")
    count = 2400 if name.startswith("deit3") else 800
    if (meta.get("protocol") != PROTOCOL or not meta.get("complete") or meta.get("model") != name
            or meta.get("seed") != seed or meta.get("kappa") != kappa
            or meta.get("train_images") != count or not training_protocol_matches(meta)):
        raise ValueError(f"Not a completed A1 run: {folder}")
    family = "deit3" if name.startswith("deit3") else "dinov2"
    manifest = read_json(Path(a1_output) / "manifests" / f"train_{family}_seed{seed}.json")
    if digest(manifest) != meta["manifest_sha256"]:
        raise ValueError(f"Training manifest mismatch: {folder}")
    path = folder / "rtokens.pt"
    if sha256(path) != meta["tokens_sha256"]:
        raise ValueError(f"Token checksum mismatch: {path}")
    tokens = torch.load(path, map_location="cpu", weights_only=True)["rtokens"].detach().float()
    if tokens.shape[:2] != (1, kappa) or not torch.isfinite(tokens).all():
        raise ValueError(f"Invalid token tensor: {path}")
    return tokens.to(device), {"path": str(path.resolve()), "sha256": meta["tokens_sha256"], "seed": seed}
