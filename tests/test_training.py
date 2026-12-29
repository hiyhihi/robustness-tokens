"""Offline checks of protocol integrity and numerical behavior; no weight downloads."""
import copy

import pytest
import torch
from torch import nn

from src.data.transforms import normalize, unnormalize
from src.models.dinov2 import DinoV2Robustifier
from src.models.lora_dinov2 import LoRAQV
from src.common import read_json, run_dir
from src.analysis.cost import merge_lora
from src.data.imagenet import make_manifest, save_manifest, subset_from_manifest, image_root
from src.analysis.probes import PaperAttentionProbe as AttentionProbe
from src.analysis.mechanism import _stats
from src.training.tokens import train_one


class Attention(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.num_heads, self.scale = 2, (dim // 2) ** -.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop, self.proj_drop = nn.Identity(), nn.Identity()

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, 2, c // 2).permute(2, 0, 3, 1, 4).unbind(0)
        weights = ((q * self.scale) @ k.transpose(-2, -1)).softmax(-1)
        return self.proj((weights @ v).transpose(1, 2).reshape(b, n, c))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()

    def forward(self, x):
        return x + self.attn(x)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Conv2d(3, 8, 2, 2)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 8))
        self.register_tokens = None
        self.blocks = nn.ModuleList([Block(), Block()])
        self.norm = nn.LayerNorm(8)

    def patch_embed(self, x):
        return self.embed(x).flatten(2).transpose(1, 2)

    def interpolate_pos_encoding(self, x, w, h):
        return torch.zeros_like(x)


class Dataset(torch.utils.data.Dataset):
    def __init__(self, root, n=800):
        self.root = str(root)
        self.samples = [(str(root / f"class/{i:04}.png"), 0) for i in range(n)]
        self.class_to_idx = {"class": 0}
        self.images = normalize(torch.rand(8, 3, 4, 4))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.images[i % len(self.images)], 0


@pytest.fixture
def tiny_model(monkeypatch):
    monkeypatch.setattr(torch.hub, "load", lambda *a, **kw: Backbone())
    return DinoV2Robustifier("dinov2_vitb14", n_rtokens=2, enable_robust=True).eval()


def test_manifests_reject_wrong_split_order_and_overwrite(tmp_path):
    dataset = Dataset(tmp_path / "train", n=10)
    path = tmp_path / "manifest.json"
    manifest = make_manifest(dataset, [3, 1, 8], "train", 0)
    save_manifest(path, manifest)
    subset, _ = subset_from_manifest(dataset, path, "train", 3)
    assert subset.indices == [3, 1, 8]
    with pytest.raises(ValueError, match="Wrong protocol or split"):
        subset_from_manifest(dataset, path, "val")
    changed = Dataset(tmp_path / "train", n=10)
    changed.samples.reverse()
    with pytest.raises(ValueError, match="identity changed"):
        subset_from_manifest(changed, path, "train")
    with pytest.raises(ValueError, match="Existing manifest differs"):
        save_manifest(path, make_manifest(dataset, [0, 1, 2], "train", 0))
    (tmp_path / "val").mkdir()
    with pytest.raises(ValueError, match="both train/ and val/"):
        image_root(tmp_path)


def test_attention_probe_equivalence_mask_and_restoration(tiny_model):
    images = torch.rand(2, 3, 4, 4)
    reference = tiny_model(images)
    original = tiny_model.model.blocks[0].attn.forward
    with AttentionProbe(tiny_model) as probe:
        torch.testing.assert_close(tiny_model(images), reference)
        assert set(probe.values) == {0, 1}
        assert all(torch.all((v["rt"] >= 0) & (v["rt"] <= 1)) for v in probe.values.values())
    assert tiny_model.model.blocks[0].attn.forward == original
    with AttentionProbe(tiny_model, block_from=0) as probe:
        blocked = tiny_model(images)
        assert all(torch.count_nonzero(v["rt"]) == 0 for v in probe.values.values())
        assert not torch.allclose(blocked, reference)
    with pytest.raises(RuntimeError):
        with AttentionProbe(tiny_model):
            raise RuntimeError("interrupted")
    torch.testing.assert_close(tiny_model(images), reference)


@pytest.mark.parametrize("numeric_names", [("attn_drop",), ("proj_drop",), ("attn_drop", "proj_drop")])
def test_attention_probe_supports_numeric_dropout(tiny_model, numeric_names):
    import types
    import torch.nn.functional as F

    # Mimic the SDPA backbone implementation seen on the GPU host.
    def sdpa_forward(attn, x):
        b, n, c = x.shape
        q, k, v = attn.qkv(x).reshape(b, n, 3, attn.num_heads, c // attn.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        p = attn.attn_drop if isinstance(attn.attn_drop, float) else 0.
        result = F.scaled_dot_product_attention(q, k, v, scale=attn.scale,
                    dropout_p=p if attn.training else 0.).transpose(1, 2).reshape(b, n, c)
        result = attn.proj(result)
        return (F.dropout(result, attn.proj_drop, training=attn.training)
                if isinstance(attn.proj_drop, float) else attn.proj_drop(result))

    originals = []
    for block in tiny_model.model.blocks:
        attn = block.attn
        for name in numeric_names:
            delattr(attn, name)
            setattr(attn, name, 0.3)
        attn.forward = types.MethodType(sdpa_forward, attn)
        originals.append(attn.forward)
    images = torch.rand(2, 3, 4, 4)
    reference = tiny_model(images)
    with AttentionProbe(tiny_model) as probe:
        torch.testing.assert_close(tiny_model(images), reference, atol=1e-5, rtol=1e-5)
        assert set(probe.values) == {0, 1}
    with AttentionProbe(tiny_model, block_from=0) as probe:
        assert not torch.allclose(tiny_model(images), reference)
        assert all(torch.count_nonzero(mass["rt"]) == 0 for mass in probe.values.values())
    for block, original in zip(tiny_model.model.blocks, originals):
        assert block.attn.forward == original
    torch.testing.assert_close(tiny_model(images), reference)


def test_checkpointing_preserves_token_and_image_gradients(tiny_model):
    model = tiny_model
    baseline = copy.deepcopy(model)
    model.gradient_checkpointing = True
    images = torch.rand(2, 3, 4, 4, requires_grad=True)
    image_reference = images.detach().clone().requires_grad_()
    model(images).square().mean().backward()
    baseline(image_reference).square().mean().backward()
    torch.testing.assert_close(model.rtokens.grad, baseline.rtokens.grad)
    torch.testing.assert_close(images.grad, image_reference.grad)
    assert model.rtokens.grad.norm() > 0
    assert all(p.grad is None for p in model.model.parameters())


def test_token_load_keeps_optimizer_parameter_identity(tiny_model, tmp_path):
    original = tiny_model.rtokens
    optim = torch.optim.Adam(tiny_model.get_trainable_parameters())
    path = tmp_path / "tokens.pt"
    torch.save({"rtokens": torch.ones_like(original)}, path)
    tiny_model.load_rtokens(path)
    assert tiny_model.rtokens is original
    assert optim.param_groups[0]["params"][0] is tiny_model.rtokens
    torch.testing.assert_close(tiny_model.rtokens, torch.ones_like(original))


def test_lora_merge_matches_active_features():
    class Features(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([Block()])

        def forward_features(self, x):
            out = self.blocks[0](x)
            return {"x_norm_clstoken": out[:, 0], "x_norm_patchtokens": out[:, 1:]}

    wrapper = nn.Module()
    wrapper.backbone = Features()
    layer = LoRAQV(wrapper.backbone.blocks[0].attn.qkv, rank=2)
    with torch.no_grad():
        layer.B_q.normal_()
        layer.B_v.normal_()
    wrapper.backbone.blocks[0].attn.qkv = layer
    x = torch.randn(2, 5, 8)
    reference = wrapper.backbone.forward_features(x)
    merged = merge_lora(wrapper)
    expected = torch.cat([reference["x_norm_clstoken"].unsqueeze(1), reference["x_norm_patchtokens"]], 1)
    torch.testing.assert_close(merged(x), expected)
    assert all(not isinstance(m, LoRAQV) for m in merged.modules())


def test_training_writes_local_artifacts_and_rejects_conflicting_resume(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.hub, "load", lambda *a, **kw: Backbone())
    dataset = Dataset(tmp_path / "train")
    manifest = tmp_path / "manifests/train_dinov2_seed0.json"
    save_manifest(manifest, make_manifest(dataset, range(800), "train", 0))
    metadata = train_one("dinov2_vitb14", 0, 10, dataset, tmp_path,
                         torch.device("cpu"), workers=0, steps=2)
    folder = run_dir(tmp_path, "dinov2_vitb14", 0)
    assert metadata["complete"] and not metadata["official_a1"]
    assert read_json(folder / "metadata.json")["tokens_sha256"]
    assert len((folder / "training.csv").read_text().splitlines()) == 3
    assert (folder / "last.ckpt").is_file()
    # Identical completed commands can safely resume without retraining.
    assert train_one("dinov2_vitb14", 0, 10, dataset, tmp_path,
                     torch.device("cpu"), workers=0, steps=2) == metadata
    with pytest.raises(FileExistsError):
        train_one("dinov2_vitb14", 0, 10, dataset, tmp_path,
                  torch.device("cpu"), workers=0, steps=3)


def test_bootstrap_is_reproducible_and_handles_constant_values():
    import numpy as np
    a = _stats([[1], [2], [3]], ["x"], np.random.default_rng(0), 100)["x"]
    b = _stats([[1], [2], [3]], ["x"], np.random.default_rng(0), 100)["x"]
    assert a == b and a["mean"] == 2
    assert _stats([[4], [4], [4]], ["x"], np.random.default_rng(0), 100)["x"]["ci95"] == [4, 4]


def test_offline_pipeline_train_curve_cost_and_summary(tmp_path, monkeypatch):
    """Exercise artifact handoffs with a tiny network and 1,000 synthetic images."""
    from src.analysis.cost import run_cost
    from src.analysis.summary import summarize_runs
    from src.training.tokens import plot_curve
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.hub, "load", lambda *a, **kw: Backbone())
    train = Dataset(tmp_path / "train")
    val = Dataset(tmp_path / "val", n=10000)
    save_manifest(tmp_path / "manifests/train_dinov2_seed0.json",
                  make_manifest(train, range(800), "train", 0))
    save_manifest(tmp_path / "manifests/mechanism.json",
                  make_manifest(val, range(1000), "val"))
    save_manifest(tmp_path / "manifests/e1.json",
                  make_manifest(val, range(10000), "val"))
    train_one("dinov2_vitb14", 0, 10, train, tmp_path, torch.device("cpu"), workers=0)
    plot_curve(tmp_path)
    assert (tmp_path / "b4/training_curve.png").is_file()
    run_cost(val, tmp_path, torch.device("cpu"), seeds=[0], warmup=1, repeats=2)
    cost = read_json(tmp_path / "b2/measurements.json")
    assert len(cost) == 7
    assert {r["method"] for r in cost if r["status"] == "missing_artifact"} == {"rt_k1", "rt_k50", "lora_merged"}
    assert all(r["latency_ms"] > 0 for r in cost if r["status"] == "complete")
    assert not read_json(tmp_path / "b2/metadata.json")["complete"]
    summarize_runs(tmp_path)
    result = read_json(tmp_path / "summary.json")
    assert result["a1"]["dinov2_vitb14"]["seeds"] == [0]
    assert result["c1"]["seeds"] == []
    assert not result["complete_a1"] and not result["c1"]["complete"]
