"""Offline C1 scientific checks: CLS, pooling, E1 membership, masking and handoffs."""
import csv
import hashlib
import io
import sys
import types

import numpy as np
import pytest
import torch
from torch import nn

from test_training import Backbone, Dataset
from src.data.transforms import normalize, unnormalize
from src.models.dinov2 import DinoV2Robustifier
from src.analysis.controls import CONFIGS, controls, use_tokens
from src.analysis.mechanism_data import PaperValidation, e1_id, prepare_paper_validation
from src.analysis.mechanism import aggregate_paper, feature_pgd, pooled, replot_paper, run_paper_mechanism
from src.analysis.probes import CLSProbe, PaperAttentionProbe
from src.common import digest, read_json, run_dir, write_json
from src.data.imagenet import make_manifest, save_manifest
from src.training.tokens import train_one


def backbone_loader(repo, name, **kwargs):
    model = Backbone()
    if name.endswith("_reg"):
        model.register_tokens = nn.Parameter(torch.randn(1, 4, 8) * .01)
        model.num_register_tokens = 4
    return model


def test_cls_probe_excludes_large_patch_coordinates():
    model = nn.Module()
    model.model = nn.Module()
    model.model.blocks = nn.ModuleList([nn.Identity()])
    tokens = torch.tensor([[[1., -3.], [10000., -20000.]]])
    with CLSProbe(model) as probe:
        model.model.blocks[0](tokens)
    assert probe.values[0].item() == 3


def test_patch_pooling_is_before_cosine_and_excludes_cls():
    class Tokens(nn.Module):
        def forward(self, x):
            return torch.tensor([[[900., 900.], [1., 0.], [0., 3.]]]).expand(len(x), -1, -1)
    torch.testing.assert_close(pooled(Tokens(), torch.empty(1)), torch.tensor([[.5, 1.5]]))


def test_paper_attention_equivalence_mass_masking_and_register_queries(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.hub, "load", backbone_loader)
    wrapper = DinoV2Robustifier("dinov2_vitb14_reg", n_rtokens=2, enable_robust=True).eval()
    images = torch.rand(2, 3, 4, 4)
    reference = wrapper(images)
    original = wrapper.model.blocks[0].attn.forward
    with PaperAttentionProbe(wrapper, topk=2) as probe:
        torch.testing.assert_close(wrapper(images), reference, atol=1e-5, rtol=1e-5)
        assert set(probe.values[0]) == {"rt", "patch", "register"}
        assert all(torch.all((value >= 0) & (value <= 1)) for value in probe.values[0].values())
    assert wrapper.model.blocks[0].attn.forward == original
    with PaperAttentionProbe(wrapper, block_from=0, topk=2) as probe:
        assert not torch.allclose(wrapper(images), reference)
        assert all(torch.count_nonzero(v["rt"]) == 0 for v in probe.values.values())
    with pytest.raises(RuntimeError):
        with PaperAttentionProbe(wrapper):
            raise RuntimeError("interrupted")
    assert not wrapper.model.blocks[0]._forward_pre_hooks
    with use_tokens(wrapper, None), PaperAttentionProbe(wrapper, topk=2) as probe:
        wrapper(images)
        assert torch.count_nonzero(probe.values[0]["rt"]) == 0
        assert torch.all(probe.values[0]["register"] > 0)


def test_paper_pgd_fixed_steps_pixel_budget_and_no_weight_grads():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.))
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            red = unnormalize(x)[:, 0].mean((1, 2)) * self.weight
            patch = torch.stack([red, torch.ones_like(red)], -1)
            return torch.stack([patch * 1000, patch, patch], 1)

    model = Model()
    pixels = torch.full((3, 3, 4, 4), .5)
    adv = feature_pgd(model, normalize(pixels), steps=7)
    assert model.calls == 8
    assert (unnormalize(adv) - pixels).abs().max() <= 8/255 + 1e-6
    assert model.weight.grad is None
    torch.testing.assert_close(feature_pgd(model, normalize(pixels), steps=2, epsilon=0), normalize(pixels))


def test_control_metadata_does_not_relabel_a1_time_memory_or_random_training(tmp_path, monkeypatch):
    from src.common import load_trained
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.hub, "load", backbone_loader)
    dataset = Dataset(tmp_path / "train")
    save_manifest(tmp_path / "manifests/train_dinov2_seed0.json", make_manifest(dataset, range(800), "train", 0))
    train_one("dinov2_vitb14", 0, 10, dataset, tmp_path, torch.device("cpu"), workers=0)
    model, meta = load_trained(tmp_path, "dinov2_vitb14", device="cpu")
    original = model.rtokens
    tokens, sources = controls(model, meta, tmp_path, 0, train_dataset=dataset, prepare=True, device="cpu")
    assert model.rtokens is original
    assert set(tokens) == set(CONFIGS)
    for name in set(CONFIGS) - {"undefended", "full"}:
        generated = sources[name]["training"]
        assert generated["train_seconds"] >= 0 and generated.get("timing_definition")
        assert "official_a1" not in generated
    assert sources["random"]["training"]["steps"] == 0
    assert sources["random"]["training"]["train_images"] == 0
    assert sources["random"]["training"]["train_seconds"] == 0
    assert sources["inv_only"]["training"]["train_images"] == 800


@pytest.mark.parametrize("flags", [[], ["--hf-val"]])
def test_mechanism_hf_route_without_local_imagenet(tmp_path, monkeypatch, flags):
    from src.training import __main__ as cli
    from src.data import imagenet as data
    from src.analysis import mechanism_data as c1_data, mechanism as c1_paper
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("IMAGENET_DIR", raising=False)
    monkeypatch.setattr(data, "image_root", lambda *a: pytest.fail("must not require ImageNet root"))
    dataset, calls = object(), []
    monkeypatch.setattr(c1_data, "prepare_paper_validation", lambda *a: dataset)
    monkeypatch.setattr(c1_paper, "run_paper_mechanism", lambda *a, **kw: calls.append((a, kw)))
    monkeypatch.setattr(sys, "argv", ["src.training", "mechanism", "--device", "cpu", "--output", str(tmp_path), "--seed", "2", *flags])
    cli.main()
    assert calls[0][0][0] is dataset and calls[0][1]["seed"] == 2


def test_verified_hf_selection_filters_e1_and_reuses_cache(tmp_path, monkeypatch):
    from PIL import Image
    calls = []

    class Stream:
        features = {"label": types.SimpleNamespace(names=[str(i) for i in range(1000)])}

        def cast_column(self, *args):
            return self

        def __iter__(self):
            for i in [20000, *range(1, 1001)]:
                buffer = io.BytesIO()
                Image.new("RGB", (2, 2), (i % 256, i // 256, 0)).save(buffer, format="PNG")
                yield {"image": {"bytes": buffer.getvalue(), "path": f"ILSVRC2012_val_{i:08d}.JPEG"}, "label": i % 1000}

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(Image=lambda **kw: None,
        load_dataset=lambda *a, **kw: calls.append(kw) or Stream()))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=lambda:
        types.SimpleNamespace(dataset_info=lambda *a, **kw: types.SimpleNamespace(sha="fixed-commit"))))
    write_json(tmp_path / "out/manifests/train_dinov2_seed0.json", {"source": {"revision": "fixed-commit"}})
    dataset = prepare_paper_validation(tmp_path / "cache", tmp_path / "out")
    assert len(dataset) == 1000 and dataset.records[0]["e1_id"] == 1
    assert all(e1_id(r["source_path"]) is not None for r in dataset.records)
    assert calls[0]["split"] == "validation" and calls[0]["streaming"]
    monkeypatch.setitem(sys.modules, "datasets", None)
    assert len(prepare_paper_validation(tmp_path / "cache", tmp_path / "out")) == 1000
    records = read_json(tmp_path / "cache/dataset.json")
    records["samples"][0]["source_path"] = "ILSVRC2012_val_20000.JPEG"
    write_json(tmp_path / "cache/dataset.json", records)
    with pytest.raises(ValueError, match="E1 membership"):
        PaperValidation(tmp_path / "cache")


def test_c1_v2_offline_full_run_resume_replot_and_aggregate(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.hub, "load", backbone_loader)
    train, val = Dataset(tmp_path / "train"), Dataset(tmp_path / "val", n=1000)
    val.samples = [(str(tmp_path / "val" / f"ILSVRC2012_val_{i+1:08d}.JPEG"), 0) for i in range(1000)]
    save_manifest(tmp_path / "manifests/mechanism_paper.json", make_manifest(val, range(1000), "val"))
    for seed in (0, 1, 2):
        save_manifest(tmp_path / "manifests" / f"train_dinov2_seed{seed}.json", make_manifest(train, range(800), "train", seed))
        train_one("dinov2_vitb14", seed, 10, train, tmp_path, torch.device("cpu"), workers=0)
        raw = {name: (run_dir(tmp_path, "dinov2_vitb14", seed) / name).read_bytes()
               for name in ("metadata.json", "rtokens.pt", "training.csv")}
        folder = run_paper_mechanism(val, tmp_path, torch.device("cpu"), seed=seed, workers=0,
            batch_size=250, repeats=10, topk=2, correlation_layer=2, prepare_controls=True, train_dataset=train)
        summary = read_json(folder / "summary.json")
        assert read_json(folder / "metadata.json")["complete"]
        assert set(summary["configurations"]) == set(CONFIGS)
        assert summary["spearman_across_configurations"]["n_configurations"] == 8
        assert summary["configurations"]["full"]["layers"]["1"]["cls_clean"]["n"] == 1000
        assert (folder / "figure2.png").stat().st_size > 1000
        assert (folder / "figure6.pdf").stat().st_size > 1000
        assert all((run_dir(tmp_path, "dinov2_vitb14", seed) / name).read_bytes() == value for name, value in raw.items())
        # Repeating the same command validates and skips, never appends duplicate data.
        before = (folder / "samples.csv").read_bytes()
        run_paper_mechanism(val, tmp_path, torch.device("cpu"), seed=seed, workers=0,
            batch_size=250, repeats=10, topk=2, correlation_layer=2, train_dataset=train)
        assert (folder / "samples.csv").read_bytes() == before
        replot_paper(tmp_path, seed, repeats=10, correlation_layer=2)
    aggregate = aggregate_paper(tmp_path, repeats=10)
    summary = read_json(aggregate / "summary.json")
    assert summary["seed_statistics"]["full"]["1"]["cossim"]["n_seeds"] == 3
    assert set(summary["per_seed_spearman"]) == {"0", "1", "2"}
    # Correlation really uses one mean per configuration, not 1,000 image points.
    from scipy.stats import spearmanr
    points = summary["spearman_across_configurations"]["points"]
    rho, p = spearmanr([p["gap_reduction"] for p in points], [p["cossim"] for p in points])
    assert summary["spearman_across_configurations"]["rho"] == pytest.approx(rho)
    # A changed raw file must not silently acquire regenerated plots or count as complete.
    folder = tmp_path / "c1_paper/seed0_t1"
    with (folder / "samples.csv").open("a") as f:
        f.write("bad,row\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        replot_paper(tmp_path, 0, 10, 2)
