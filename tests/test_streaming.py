"""Offline A1 streaming/cache integrity and both model-family training checks."""
import io
import sys
import types

import pytest
import torch
from PIL import Image

from src.common import read_json, run_dir
from src.data.imagenet import subset_from_manifest
from src.data.streaming import CachedTrain
from src.training.tokens import train_one
from test_training import Backbone, Dataset


@pytest.mark.parametrize("family,model_name,count", [
    ("dinov2", "dinov2_vitb14", 800),
    ("deit3", "deit3_base_patch16_224", 2400),
])
def test_a1_both_families_and_attack_config(tmp_path, monkeypatch, family, model_name, count):
    from src.data.imagenet import make_manifest, save_manifest
    original_cosine = torch.nn.functional.cosine_similarity
    train_dims = []

    def train_cosine(*args, **kwargs):
        train_dims.append(kwargs.get("dim"))
        return original_cosine(*args, **kwargs)

    import src.attacks.features as feature_module
    monkeypatch.setattr(feature_module, "cosine_similarity", train_cosine)
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.hub, "load", lambda *a, **kw: Backbone())

    class DeiTBackbone(Backbone):
        def __init__(self):
            super().__init__()
            self.embed_dim = 8
            self.patch_drop = torch.nn.Identity()
            self.norm_pre = torch.nn.Identity()

        def _pos_embed(self, x):
            return torch.cat((self.cls_token.expand(len(x), -1, -1), x), 1)

    monkeypatch.setitem(sys.modules, "timm", types.SimpleNamespace(create_model=lambda *a, **kw: DeiTBackbone()))
    dataset = Dataset(tmp_path / "train", n=count)
    manifest = tmp_path / "manifests" / f"train_{family}_seed0.json"
    save_manifest(manifest, make_manifest(dataset, range(count), "train", 0))
    metadata = train_one(model_name, 0, 10, dataset, tmp_path, torch.device("cpu"),
                         workers=0, steps=2, attack_steps=3)
    folder = run_dir(tmp_path, model_name, 0)
    assert metadata["complete"] and metadata["attack"]["steps"] == 3
    assert metadata["attack"]["lr"] == 2 / 255
    assert metadata["recipe"] == "paper"
    assert metadata["attack"]["image_mse_weight"] == 0
    assert metadata["feature_pooling"] == "mean_patch_excluding_cls"
    assert train_dims and set(train_dims) == {-1}
    assert metadata["attack"]["max_mse"] is None
    assert metadata["train_images"] == count
    assert (folder / "training.csv").exists()
    assert (folder / "rtokens.pt").exists()
    # A different attack budget cannot silently reuse an old completed token.
    with pytest.raises(FileExistsError):
        train_one(model_name, 0, 10, dataset, tmp_path, torch.device("cpu"),
                  workers=0, steps=2, attack_steps=4)
    original_metadata = (folder / "metadata.json").read_bytes()
    original_tokens = (folder / "rtokens.pt").read_bytes()
    with pytest.raises(FileExistsError):
        train_one(model_name, 0, 10, dataset, tmp_path, torch.device("cpu"),
                  workers=0, steps=2, attack_steps=3, attack_lr=0.01)
    assert (folder / "metadata.json").read_bytes() == original_metadata
    assert (folder / "rtokens.pt").read_bytes() == original_tokens
    # Explicit replacement changes only this run and truncates its old log.
    replacement = train_one(model_name, 0, 10, dataset, tmp_path, torch.device("cpu"),
                            workers=0, steps=2, attack_steps=4, overwrite_run=True)
    assert replacement["complete"] and replacement["attack"]["steps"] == 4
    assert read_json(folder / "metadata.json")["attack"]["steps"] == 4
    assert len((folder / "training.csv").read_text().splitlines()) == 3
    assert len(list(folder.glob("*.ckpt"))) == 1
    # Running again after replacement skips the matching result, even with the flag.
    assert train_one(model_name, 0, 10, dataset, tmp_path, torch.device("cpu"),
                     workers=0, steps=2, attack_steps=4, overwrite_run=True) == replacement


def test_lightweight_selection_trains_and_loads_without_claiming_uniform(tmp_path, monkeypatch):
    from src.data.imagenet import make_manifest, save_manifest
    from src.data.streaming import SAMPLING
    from src.common import load_trained
    from src.attacks.features import training_protocol_matches
    from src.analysis.controls import controls
    torch.set_num_threads(1)
    dataset = Dataset(tmp_path / "train", n=2400)
    dataset.source_metadata = {"sampling": SAMPLING}
    save_manifest(tmp_path / "manifests/train_dinov2_seed0.json", make_manifest(dataset, range(800), "train", 0))
    monkeypatch.setattr(torch.hub, "load", lambda *a, **kw: Backbone())
    meta = train_one("dinov2_vitb14", 0, 10, dataset, tmp_path, torch.device("cpu"), workers=0)
    assert meta["training_protocol_compliant"] and training_protocol_matches(meta)
    assert not meta["sampling_uniform"] and not meta["paper_protocol_compliant"]
    model, loaded = load_trained(tmp_path, "dinov2_vitb14", device="cpu")
    assert loaded["tokens_sha256"] == meta["tokens_sha256"]
    with pytest.raises(ValueError, match="Missing C1 Table8 controls"):
        controls(model, loaded, tmp_path, 0, device="cpu")


def test_default_preparation_routes_to_lightweight_streaming(tmp_path, monkeypatch):
    import dotenv
    from src.data import streaming as hf_data
    from src.training.stream import main
    calls = []
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.setattr(hf_data, "prepare_seed", lambda *a, **kw: calls.append((a,kw)) or types.SimpleNamespace(source_metadata={"revision":"commit"}))
    monkeypatch.setattr(sys, "argv", ["src.training.stream", "--prepare-only", "--cache", str(tmp_path / "cache"), "--seeds", "0"])
    main()
    assert len(calls) == 1 and calls[0][0][2] == 0 and calls[0][0][4] == 1000


def test_streaming_stops_at_budget_resumes_and_reuses_without_network(tmp_path, monkeypatch):
    from src.data.streaming import prepare_seed, REPO
    from pathlib import Path
    calls, state = [], {"interrupt": True}

    class Stream:
        features = {"label": types.SimpleNamespace(names=[str(i) for i in range(1000)])}
        def cast_column(self, *a):
            return self
        def shuffle(self, **kw):
            calls.append(kw)
            return self
        def __iter__(self):
            for i in range(2500):
                if state["interrupt"] and i == 350:
                    raise KeyboardInterrupt()
                value = max(0, i-1)
                raw = io.BytesIO()
                Image.new("RGB", (2, 2), (value % 256, value // 256, 0)).save(raw, format="PNG")
                state["last_position"] = i
                yield {"image": {"bytes": raw.getvalue(), "path": f"train_{value}.png"}, "label": value % 1000}
    def load(*a, **kw):
        assert a[0] == REPO and kw["streaming"] and kw["split"] == "train"
        assert kw["revision"] == "fixed-commit"
        return Stream()
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(Image=lambda **kw: None, load_dataset=load))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=lambda: types.SimpleNamespace(
        dataset_info=lambda *a, **kw: types.SimpleNamespace(sha="fixed-commit"))))
    cache, output = tmp_path / "cache", tmp_path / "output"
    with pytest.raises(KeyboardInterrupt):
        prepare_seed(cache, output, 0)
    assert not (cache / "seed0/dataset.json").exists()
    partial = read_json(cache / "seed0/partial.json")
    assert len(partial["samples"]) == 349
    first = cache / "seed0" / partial["samples"][0]["path"]
    before = first.stat().st_mtime_ns
    state["interrupt"] = False
    dataset = prepare_seed(cache, output, 0)
    assert len(dataset) == 2400 and state["last_position"] == 2400
    assert first.stat().st_mtime_ns == before
    assert len({r["sha256"] for r in dataset.records}) == 2400
    dino = read_json(output / "manifests/train_dinov2_seed0.json")
    deit = read_json(output / "manifests/train_deit3_seed0.json")
    assert len(dino["samples"]) == 800 and dino["samples"] == deit["samples"][:800]
    assert calls == [{"seed": 0, "buffer_size": 1000}]*2
    monkeypatch.setitem(sys.modules, "datasets", None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert len(prepare_seed(cache, output, 0)) == 2400
    with pytest.raises(ValueError, match="cache differs"):
        prepare_seed(cache, output, 0, buffer_size=2000)
