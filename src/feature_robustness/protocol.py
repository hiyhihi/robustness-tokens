"""Read A1 artifacts once and swap tokens on a single backbone instance."""
import hashlib
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

from src.attacks.features import training_protocol_matches
from src.common import PROTOCOL, digest, read_json, run_dir


def surrogate_seed(seed):
    return (seed + 1) % 3


def load_a1_tokens(output, name, seed, kappa=10):
    folder = run_dir(output, name, seed, kappa)
    meta = read_json(folder / "metadata.json")
    count = 2400 if name.startswith("deit3") else 800
    if (meta.get("protocol") != PROTOCOL or meta.get("complete") is not True
            or meta.get("model") != name or meta.get("seed") != seed or meta.get("kappa") != kappa
            or not training_protocol_matches(meta)):
        raise ValueError(f"Not a complete matching A1 run with the required training recipe: {folder}")
    family = "deit3" if name.startswith("deit3") else "dinov2"
    manifest = read_json(Path(output) / "manifests" / f"train_{family}_seed{seed}.json")
    if (manifest.get("protocol") != PROTOCOL or manifest.get("split") != "train"
            or manifest.get("seed") != seed or len(manifest.get("indices", [])) != count
            or len(set(manifest["indices"])) != count
            or len(manifest.get("samples", [])) != count
            or digest(manifest) != meta.get("manifest_sha256")):
        raise ValueError(f"A1 training manifest mismatch: {folder}")
    path = folder / "rtokens.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta.get("tokens_sha256"):
        raise ValueError(f"A1 token checksum mismatch: {path}")
    tokens = torch.load(path, map_location="cpu", weights_only=True)["rtokens"].detach()
    if (tokens.ndim != 3 or tokens.shape[:2] != (1, kappa)
            or not tokens.is_floating_point() or not torch.isfinite(tokens).all()):
        raise ValueError(f"Invalid A1 token tensor: {path}")
    return tokens.float(), meta


def large_model(name):
    return "vitg14" in name or "huge" in name


class FeatureModel(nn.Module):
    """Raw pixels -> mean patch features, excluding CLS/register/robust tokens."""

    def __init__(self, wrapper, precision="fp32"):
        super().__init__()
        self.wrapper = wrapper.eval().requires_grad_(False)
        self.precision = precision
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    @property
    def attack_token(self):
        return self.wrapper.rtokens if self.wrapper.enable_robust else None

    @contextmanager
    def using(self, tokens):
        enabled, original = self.wrapper.enable_robust, self.wrapper.rtokens
        try:
            self.wrapper.enable_robust = tokens is not None
            if tokens is not None:
                if tokens.shape != original.shape:
                    raise ValueError(f"A1 token dimension mismatch: {tokens.shape} != {original.shape}")
                self.wrapper.rtokens = nn.Parameter(tokens.to(original), requires_grad=True)
            yield self
        finally:
            self.wrapper.enable_robust, self.wrapper.rtokens = enabled, original

    def forward(self, pixels):
        with torch.autocast(pixels.device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16"):
            features = self.wrapper((pixels - self.mean) / self.std)
        return features[:, 1:].float().mean(1)


def build_model(name, device, precision="auto", batch_size=8):
    from src.models.utils import get_model
    large = large_model(name)
    precision = ("bf16" if large else "fp32") if precision == "auto" else precision
    if large and (precision != "bf16" or batch_size != 1):
        raise ValueError("DINOv2-G / DeiT-III-H require batch size 1 and bf16")
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bf16")
    wrapper = get_model(name=name, n_rtokens=10).to(device).eval()
    wrapper.gradient_checkpointing = large
    return FeatureModel(wrapper, precision).to(device).eval()
