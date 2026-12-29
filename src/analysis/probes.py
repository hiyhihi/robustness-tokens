"""CLS activation and explicit attention probes for paper Figures 2 and 6."""
import types

import torch

def _apply_dropout(x, dropout, training):
    if callable(dropout):
        return dropout(x)
    return torch.nn.functional.dropout(x, p=float(dropout), training=training)


class CLSProbe:
    def __init__(self, wrapper):
        self.wrapper, self.values, self.handles = wrapper, {}, []

    def __enter__(self):
        for layer, block in enumerate(self.wrapper.model.blocks):
            def hook(module, inputs, output, layer=layer):
                self.values[layer] = output[:, 0].float().abs().amax(-1).detach().cpu()
            self.handles.append(block.register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()


class PaperAttentionProbe:
    """Mean over heads and CLS+patch queries; matched top-k pre-block patch norms.

    Register and RT queries are excluded. Top-k positions are chosen separately
    for each image/layer from the block input BEFORE attention LayerNorm.
    """
    def __init__(self, wrapper, topk=10, block_from=None, record=True):
        self.wrapper, self.topk, self.block_from, self.record = wrapper, topk, block_from, record
        self.values, self.originals, self.handles, self.positions = {}, [], [], {}

    def __enter__(self):
        reg = int(getattr(self.wrapper.model, "num_register_tokens", 0))
        for layer, block in enumerate(self.wrapper.model.blocks):
            def before(module, inputs, layer=layer):
                rt = self.wrapper.n_rtokens if self.wrapper.enable_robust else 0
                patches = inputs[0][:, 1 + reg: -rt if rt else None]
                self.positions[layer] = patches.float().norm(dim=-1).topk(min(self.topk, patches.shape[1]), dim=-1).indices + 1 + reg
            if self.record:
                self.handles.append(block.register_forward_pre_hook(before))
            attention = block.attn
            self.originals.append((attention, attention.forward))

            def forward(attn, x, attn_bias=None, layer=layer):
                if attn_bias is not None:
                    raise ValueError("C1 expects dense image batches")
                b, n, c = x.shape
                qkv = attn.qkv(x).reshape(b, n, 3, attn.num_heads, c // attn.num_heads)
                q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
                if hasattr(attn, "q_norm"):
                    q = attn.q_norm(q)
                if hasattr(attn, "k_norm"):
                    k = attn.k_norm(k)
                scores = (q * attn.scale) @ k.transpose(-2, -1)
                rt = self.wrapper.n_rtokens if self.wrapper.enable_robust else 0
                if rt and self.block_from is not None and layer >= self.block_from:
                    scores[..., -rt:] = float("-inf")
                weights = scores.softmax(-1)
                if self.record:
                    end = n - rt
                    queries = torch.cat((torch.arange(1, device=x.device), torch.arange(1 + reg, end, device=x.device)))
                    # Average queries first: avoids materializing additional full attention matrices.
                    received = weights.index_select(2, queries).mean((1, 2))
                    mass = {"patch": received.gather(1, self.positions[layer]).sum(-1),
                            "rt": received[:, -rt:].sum(-1) if rt else received.new_zeros(b),
                            "register": received[:, 1:1+reg].sum(-1) if reg else received.new_zeros(b)}
                    self.values[layer] = {name: value.detach().cpu() for name, value in mass.items()}
                result = (_apply_dropout(weights, attn.attn_drop, attn.training) @ v).transpose(1, 2).reshape(b, n, c)
                return _apply_dropout(attn.proj(result), attn.proj_drop, attn.training)

            attention.forward = types.MethodType(forward, attention)
        return self

    def __exit__(self, *exc):
        for attention, original in self.originals:
            attention.forward = original
        for handle in self.handles:
            handle.remove()
