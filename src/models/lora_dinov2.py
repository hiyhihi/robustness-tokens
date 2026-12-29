"""LoRA-augmented DINOv2 model for adversarial defense comparison.

Applies rank-r LoRA to Q and V projections in every attention block.

enable_robust=True  → LoRA active  (defended forward pass)
enable_robust=False → LoRA disabled (base backbone, used for PGD surrogate / targets)
"""
import torch
import torch.nn as nn

from .dinov2 import load_dino

SUPPORTED_LORA_MODELS = [
    "lora_dinov2_vitb14",
]

_BASE_NAME = {
    "lora_dinov2_vitb14": "dinov2_vitb14",
}


class LoRAQV(nn.Module):
    """LoRA adapter for the combined QKV projection — modifies Q and V only.

    The original projection is a frozen submodule. Only the adapter matrices are optimized.
    """
    def __init__(self, qkv: nn.Linear, rank: int = 1):
        super().__init__()
        D = qkv.in_features
        self._qkv = qkv  # registered submodule → moves with model.to(device)
        self.A_q = nn.Parameter(torch.randn(D, rank) * 1e-2)
        self.B_q = nn.Parameter(torch.zeros(rank, D))
        self.A_v = nn.Parameter(torch.randn(D, rank) * 1e-2)
        self.B_v = nn.Parameter(torch.zeros(rank, D))
        self._enabled = True

    def forward(self, x):
        out = self._qkv(x)                 # [B, N, 3D]
        if not self._enabled:
            return out
        D = x.shape[-1]
        lora_q = x @ self.A_q @ self.B_q  # [B, N, D]
        lora_v = x @ self.A_v @ self.B_v  # [B, N, D]
        return torch.cat(
            [out[..., :D] + lora_q,
             out[..., D:2 * D],
             out[..., 2 * D:] + lora_v],
            dim=-1,
        )


class LoRADinoV2Wrapper(nn.Module):
    """DINOv2 with rank-r LoRA on Q,V in all attention blocks.

    Adapter interface
      - enable_robust=False → LoRA off (base backbone, for PGD / targets)
      - enable_robust=True  → LoRA on  (defended model)
      - get_trainable_parameters() → only LoRA A/B matrices
      - store_rtokens(path) → saves LoRA weights to path
    """
    def __init__(self, model_name: str, rank: int = 1, enable_robust: bool = True, *, backbone=None):
        super().__init__()
        base_name = _BASE_NAME[model_name]
        base = backbone if backbone is not None else load_dino(base_name)
        base.eval()
        for p in base.parameters():
            p.requires_grad_(False)
        self.backbone = base  # registered so accelerator moves it to GPU

        self.model_name = model_name
        self.rank = rank
        self.enable_robust = enable_robust

        # Inject LoRA into every attention block's qkv projection
        self.lora_layers = nn.ModuleList()
        for blk in base.blocks:
            lora = LoRAQV(blk.attn.qkv, rank=rank)
            blk.attn.qkv = lora
            self.lora_layers.append(lora)

    # ------------------------------------------------------------------ #
    #  Interface helpers                                                   #
    # ------------------------------------------------------------------ #

    def get_trainable_parameters(self):
        params = []
        for lora in self.lora_layers:
            params += [lora.A_q, lora.B_q, lora.A_v, lora.B_v]
        return params

    def store_rtokens(self, path: str):
        """Save only the LoRA weight matrices (small checkpoint)."""
        state = {}
        for i, lora in enumerate(self.lora_layers):
            for key in ("A_q", "B_q", "A_v", "B_v"):
                state[f"{i}.{key}"] = getattr(lora, key).data.cpu()
        torch.save(state, path)

    def load_lora(self, path: str, device=None):
        state = torch.load(path, map_location=device or "cpu", weights_only=True)
        for i, lora in enumerate(self.lora_layers):
            for key in ("A_q", "B_q", "A_v", "B_v"):
                getattr(lora, key).data.copy_(state[f"{i}.{key}"])

    # ------------------------------------------------------------------ #
    #  Forward                                                             #
    # ------------------------------------------------------------------ #

    def _set_lora(self, enabled: bool):
        for lora in self.lora_layers:
            lora._enabled = enabled

    def _features(self, x):
        out = self.backbone.forward_features(x)
        cls = out["x_norm_clstoken"]           # [B, D]
        patches = out["x_norm_patchtokens"]    # [B, N, D]
        return torch.cat([cls.unsqueeze(1), patches], dim=1)  # [B, N+1, D]

    def forward(self, x, **kwargs):
        self._set_lora(self.enable_robust)
        return self._features(x)


def get_model(name: str, rank: int = 1, enable_robust: bool = True, **_):
    if name not in SUPPORTED_LORA_MODELS:
        raise KeyError(f"{name} not supported. Pick one of {SUPPORTED_LORA_MODELS}")
    return LoRADinoV2Wrapper(name, rank=rank, enable_robust=enable_robust)
