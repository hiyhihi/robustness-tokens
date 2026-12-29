"""Offline checks for the DINOv2-B ablations and the shared training artifacts."""

import csv
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from src.ablations import experiments as engine
from src.ablations.protocol import (
    EVAL_PGD, METHODS, MODEL, REPO, ImageEntry, a1_handoff, check_e1, imagenet_labels,
)
from src.common import run_dir
from src.data.imagenet import make_manifest, save_manifest
from src.data.streaming import verify_selection
from src.downstream.models import load_tokens
from src.training.tokens import train_one
from test_training import Backbone, Dataset


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_seed_lists(seed):
    path = REPO / "splits/imagenet" / f"train_seed{seed}.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len({r["source_filename"] for r in rows}) == 2400
    assert len({r["sha256"] for r in rows}) == 2400
    records = [dict(sha256=r["sha256"], label=int(r["label"])) for r in rows]
    verify_selection(SimpleNamespace(records=records), seed)
    records.reverse()
    with pytest.raises(ValueError, match="selection differs"):
        verify_selection(SimpleNamespace(records=records), seed)


def test_validation_ids():
    labels = imagenet_labels()
    assert len(labels) == 1000
    paths = (REPO / "splits/imagenet/e1.txt").read_text().splitlines()
    assert len(paths) == 10000
    entries = [ImageEntry(f"imagenet_val/images/ILSVRC2012_val_{i:08d}.JPEG", labels[p.split("/")[1]])
               for i, p in enumerate(paths, 1)]
    check_e1(entries, labels)
    with pytest.raises(ValueError):
        check_e1(entries[::-1], labels)


def test_training_handoff(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.hub, "load", lambda *a, **kw: Backbone())
    train = Dataset(tmp_path / "train")
    path = tmp_path / "manifests/train_dinov2_seed0.json"
    save_manifest(path, make_manifest(train, range(800), "train", 0))
    train_one(MODEL, 0, 10, train, tmp_path, torch.device("cpu"), workers=0)
    tokens, meta = load_tokens(tmp_path, MODEL, 0, "cpu")
    handoff = a1_handoff(tmp_path, 0, [], path)
    assert handoff["train_manifest_verified"]
    assert handoff["token_sha256"] == meta["sha256"]
    assert tokens.shape == (1, 10, 8)
    (run_dir(tmp_path, MODEL, 0) / "rtokens.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        a1_handoff(tmp_path, 0, [], path)


@pytest.mark.parametrize("method_name", ["kappa1", "kappa20", "kappa50", "inv-only", "adv-only", "random-frozen"])
def test_ablations_on_synthetic_images(method_name, tmp_path, monkeypatch):
    torch.manual_seed(0)
    torch.set_num_threads(1)
    monkeypatch.setattr(engine, "build_official_components", lambda: (Backbone(), nn.Linear(16, 3)))
    method = next(m for m in METHODS if m.name == method_name)
    device = torch.device("cpu")
    base, victim, params = engine.build_models(method, device)
    assert victim.backbone.rtokens.shape == (1, method.kappa, 8)
    assert not any(p.requires_grad for p in base.parameters())
    initial = victim.backbone.rtokens.detach().clone()
    batch = [(torch.rand(2, 3, 4, 4), torch.tensor([1, 0]), ["first", "second"])]
    if method.train:
        engine.train(method, base, victim, params, batch, device, 0, tmp_path)
        assert not torch.equal(initial, victim.backbone.rtokens)
    else:
        assert not params
    victim.requires_grad_(False)
    assert EVAL_PGD == (30, 1 / 255)
    rows = list(engine.feature_metrics(base, victim, batch, device))
    assert [row[0] for row in rows] == ["first", "second"]
    assert all(row[-1] > 0 for row in rows)
    assert len(list(engine.clean_metrics(victim, batch, device))) == 2
