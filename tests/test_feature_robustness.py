"""Offline numerical/protocol checks for A2/A4; never download weights or data."""
import csv
import hashlib

import numpy as np
import pytest
import torch
from torch.nn.functional import cosine_similarity

from src.common import PROTOCOL, digest, read_json, run_dir, write_json
from src.feature_robustness.__main__ import main, parser
from src.feature_robustness.attacks import Attack, a4_suite, feature_attack
from src.feature_robustness.evaluate import evaluate
from src.feature_robustness.protocol import build_model, load_a1_tokens, surrogate_seed
from src.feature_robustness.smoke import TinyE1, tiny_model


@pytest.fixture
def model():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    yield tiny_model()
    torch.set_num_threads(old)


@pytest.mark.parametrize("algorithm", ["pgd", "apgd"])
def test_feature_attacks_fixed_budget_reproducible_and_keep_best(model, algorithm):
    images = TinyE1().images
    attack = Attack("test", algorithm, steps=12, restarts=2)
    logs = []
    tokens = model.wrapper.rtokens.detach().clone()
    model.wrapper.gradient_checkpointing = True
    with model.using(tokens):
        target = model(images).detach()
        adv = feature_attack(model, images, attack, torch.Generator().manual_seed(7), logs.append)
        again = feature_attack(model, images, attack, torch.Generator().manual_seed(7))
        initial = (1 - cosine_similarity(model(images), target, dim=1)).detach()
        attacked = (1 - cosine_similarity(model(adv), target, dim=1)).detach()
    torch.testing.assert_close(adv, again, rtol=0, atol=0)
    assert (adv - images).abs().max() <= 8 / 255 + 1e-6
    assert adv.min() >= 0 and adv.max() <= 1
    assert torch.all(attacked >= initial - 1e-6) and torch.any(attacked > initial + 1e-5)
    assert len(logs) == 2 * (12 + 1)
    assert [(r["restart"], r["iteration"]) for r in logs] == [(r, i) for r in range(2) for i in range(13)]
    assert all(b["best_loss"] >= a["best_loss"] - 1e-7 for a, b in zip(logs, logs[1:]))
    assert all(r["token_grad_l2"] > 0 for r in logs if r["iteration"] == 0)
    assert all(p.grad is None for p in model.parameters())
    if algorithm == "apgd":
        assert any(row["step_size"] < 2 * attack.epsilon for row in logs)


def test_more_pgd_steps_and_restarts_cannot_weaken_attacker_objective(model):
    x = TinyE1().images
    with model.using(None):
        target = model(x).detach()
        results = []
        for steps, restarts in ((3, 1), (9, 1), (9, 3)):
            adv = feature_attack(model, x, Attack("x", steps=steps, restarts=restarts),
                                 torch.Generator().manual_seed(4))
            results.append((1 - cosine_similarity(model(adv), target, dim=1)).detach())
    assert all(torch.all(b >= a - 1e-6) for a, b in zip(results, results[1:]))


def test_epsilon_one_is_full_pixel_range_and_never_stops_early(model):
    logs = []
    x = TinyE1().images
    with model.using(None):
        adv = feature_attack(model, x, Attack("sanity", "apgd", steps=9, epsilon=1.),
                             torch.Generator().manual_seed(3), logs.append)
    assert len(logs) == 10
    assert adv.min() >= 0 and adv.max() <= 1
    assert (adv - x).abs().max() > 8 / 255


def test_active_token_gradient_cannot_be_silently_disconnected():
    class Broken(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attack_token = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            # Token participates in the graph but is intentionally ineffective.
            return x.flatten(1) + 0 * self.attack_token

    with pytest.raises(RuntimeError, match="token gradient is zero"):
        feature_attack(Broken(), TinyE1().images, Attack("test", steps=1), torch.Generator())


def test_token_context_restores_state_after_exception(model):
    original, enabled = model.wrapper.rtokens, model.wrapper.enable_robust
    with pytest.raises(RuntimeError, match="interrupt"):
        with model.using(torch.ones_like(original)):
            assert model.attack_token is not original
            with model.using(None):
                assert model.attack_token is None
            assert model.attack_token is not None
            raise RuntimeError("interrupt")
    assert model.wrapper.rtokens is original and model.wrapper.enable_robust == enabled


def test_large_backbone_requirements_fail_before_loading(monkeypatch):
    from src.models import utils
    monkeypatch.setattr(utils, "get_model", lambda **kw: pytest.fail("Must not load a large backbone"))
    with pytest.raises(ValueError, match="batch size 1 and bf16"):
        build_model("dinov2_vitg14", torch.device("cpu"), batch_size=8)
    with pytest.raises(ValueError, match="batch size 1 and bf16"):
        build_model("deit3_huge_patch14_224", torch.device("cpu"), "fp32", 1)


def make_a1(tmp_path, tokens):
    manifest = {"protocol": PROTOCOL, "split": "train", "seed": 0,
                "indices": list(range(800)), "samples": [[f"class/{i}.jpg", 0] for i in range(800)]}
    write_json(tmp_path / "manifests/train_dinov2_seed0.json", manifest)
    folder = run_dir(tmp_path, "dinov2_vitb14", 0)
    folder.mkdir(parents=True)
    torch.save({"rtokens": tokens}, folder / "rtokens.pt")
    metadata = {"protocol": PROTOCOL, "complete": True, "model": "dinov2_vitb14", "seed": 0,
                "kappa": 10, "recipe": "paper", "steps": 100, "train_images": 800, "batch_size": 8,
                "optimizer": "Adam", "lr": 1e-3, "feature_pooling": "mean_patch_excluding_cls",
                "attack": {"steps": 4, "lr": 2 / 255, "eps": 8 / 255, "image_mse_weight": 0},
                "manifest_sha256": digest(manifest),
                "tokens_sha256": hashlib.sha256((folder / "rtokens.pt").read_bytes()).hexdigest()}
    write_json(folder / "metadata.json", metadata)
    return folder, metadata


def test_a1_handoff_checks_recipe_manifest_and_checksum(tmp_path):
    tokens = torch.randn(1, 10, 8)
    folder, meta = make_a1(tmp_path, tokens)
    loaded, _ = load_a1_tokens(tmp_path, "dinov2_vitb14", 0)
    torch.testing.assert_close(tokens, loaded)
    meta["recipe"] = "github"
    write_json(folder / "metadata.json", meta)
    with pytest.raises(ValueError, match="required training recipe"):
        load_a1_tokens(tmp_path, "dinov2_vitb14", 0)
    meta["recipe"] = "paper"
    write_json(folder / "metadata.json", meta)
    source = tmp_path / "manifests/train_dinov2_seed0.json"
    manifest = read_json(source)
    manifest["split"] = "val"
    meta["manifest_sha256"] = digest(manifest)
    write_json(source, manifest)
    write_json(folder / "metadata.json", meta)
    with pytest.raises(ValueError, match="training manifest mismatch"):
        load_a1_tokens(tmp_path, "dinov2_vitb14", 0)
    manifest["split"] = "train"
    meta["manifest_sha256"] = digest(manifest)
    write_json(source, manifest)
    write_json(folder / "metadata.json", meta)
    torch.save({"rtokens": tokens + 1}, folder / "rtokens.pt")
    with pytest.raises(ValueError, match="checksum"):
        load_a1_tokens(tmp_path, "dinov2_vitb14", 0)


def test_e1_uses_a1_manifest_and_rejects_wrong_ids(tmp_path, monkeypatch):
    from torchvision import datasets
    from src.feature_robustness import data
    from src.feature_robustness.data import load_e1

    class Local:
        samples = [("ILSVRC2012_val_00000002.JPEG", 0), ("ILSVRC2012_val_00000001.JPEG", 0)]

    class Subset:
        indices = [0, 1]

    monkeypatch.setattr(datasets, "ImageFolder", lambda *a: Local())
    monkeypatch.setattr(data, "subset_from_manifest", lambda *a: (Subset(), "hash"))
    with pytest.raises(ValueError, match="IDs 1..10000 in order"):
        load_e1(tmp_path, imagenet=tmp_path)


def test_t2_pairs_and_evaluation_target_is_clean_undefended(tmp_path, model, monkeypatch):
    from src.feature_robustness import evaluate as runner
    assert [surrogate_seed(s) for s in (0, 1, 2)] == [1, 2, 0]
    tokens = {s: torch.full_like(model.wrapper.rtokens, s + .1) for s in (0, 1, 2)}
    calls = []

    def unchanged(m, images, attack, rng, log):
        calls.append(None if m.attack_token is None else round(m.attack_token.mean().item(), 1))
        return images

    monkeypatch.setattr(runner, "feature_attack", unchanged)
    destination = tmp_path / "a2/model"
    meta = evaluate(model, tokens, TinyE1(), destination, [Attack("test", steps=1)],
                    seeds=[0], batch_size=2, task="a2", official=True)
    assert calls == [None, .1, 1.1]  # one backbone; victim 0 and surrogate 1
    assert not meta["official"] and meta["backbone_instances"] == 1
    with (destination / "test/per_image.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and set(rows[0]) == {"image_id", "undefended", "t1_seed0", "t2_seed0", "t3_seed0"}
    assert all(float(r["undefended"]) == pytest.approx(1., abs=1e-6) for r in rows)
    assert all(float(r["t1_seed0"]) == float(r["t2_seed0"]) == float(r["t3_seed0"]) for r in rows)
    summary = read_json(destination / "summary.json")["test"]
    assert summary["aggregate"]["t1"]["sd"] is None
    with pytest.raises(FileExistsError):
        evaluate(model, tokens, TinyE1(), destination, [Attack("test")])


@pytest.mark.parametrize("task", ["a2", "a4"])
def test_cli_smoke_produces_metrics_logs_and_figures(tmp_path, task, monkeypatch):
    monkeypatch.setattr(torch.hub, "load", lambda *a, **kw: pytest.fail("Offline smoke must never download"))
    main([task, "--smoke", "--output", str(tmp_path)])
    folder = tmp_path / task / "dinov2_vitb14"
    metadata = read_json(folder / "metadata.json")
    assert metadata["complete"] and not metadata["official"] and metadata["n_images"] == 2
    assert metadata["backbone_instances"] == 1 and metadata["checkpointing"]
    for spec in metadata["attacks"]:
        with (folder / spec["name"] / "per_image.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2 and [int(r["image_id"]) for r in rows] == [1, 2]
        assert all(np.isfinite(float(v)) for r in rows for k, v in r.items() if k != "image_id")
        with (folder / spec["name"] / "iterations.csv").open() as f:
            logs = list(csv.DictReader(f))
        # Two batches; one undefended and three token attackers each batch.
        assert len(logs) == 2 * 4 * spec["restarts"] * (spec["steps"] + 1)
    table, figure = (4, 3) if task == "a2" else (6, 7)
    for name in (f"table{table}.csv", f"table{table}.md", f"table{table}.json",
                 f"figure{figure}.png", f"figure{figure}.pdf"):
        assert (tmp_path / task / name).stat().st_size > 0


def test_suite_and_cli_defaults_match_assignment():
    suite = a4_suite()
    assert [(a.steps, a.restarts) for a in suite[:3]] == [(30, 1), (100, 1), (100, 5)]
    assert suite[3].algorithm == "apgd" and suite[3].epsilon == 8 / 255
    assert suite[4].algorithm == "apgd" and suite[4].epsilon == 1.
    a2 = parser().parse_args(["a2"])
    assert len(a2.models) == 11 and a2.seeds == [0, 1, 2]
    assert a2.attack_steps == 30 and a2.attack_alpha == 1 / 255 and a2.epsilon == 8 / 255


@pytest.mark.parametrize("kwargs", [{"steps": 0}, {"restarts": 0}, {"epsilon": 0},
                                   {"epsilon": float("nan")}, {"alpha": -1}, {"algorithm": "ce"}])
def test_invalid_attack_budgets_rejected(kwargs):
    with pytest.raises(ValueError):
        Attack("invalid", **kwargs)
