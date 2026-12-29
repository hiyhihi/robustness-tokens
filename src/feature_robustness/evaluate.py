"""Evaluate A2/A4, streaming per-image metrics and iteration logs to disk."""
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cosine_similarity
from torch.utils.data import DataLoader, Subset

from src.common import environment, write_json
from .attacks import feature_attack
from .protocol import surrogate_seed


SCENARIOS = ("undefended", "t1", "t2", "t3")


def metric_columns(seeds, scenarios):
    columns = ["undefended"] if "undefended" in scenarios else []
    return columns + [f"{scenario}_seed{seed}" for scenario in scenarios if scenario != "undefended"
                      for seed in seeds]


def score(model, images, target, tokens):
    with model.using(tokens), torch.no_grad():
        values = cosine_similarity(model(images), target, dim=1)
    if not torch.isfinite(values).all():
        raise RuntimeError("Non-finite evaluation cosine similarity")
    return values.cpu().tolist()


def evaluate(model, tokens, dataset, destination, attacks, seeds=(0, 1, 2), scenarios=SCENARIOS,
             task="a2", model_name="dinov2_vitb14", batch_size=8, workers=0, limit=None,
             provenance=None, official=False):
    """All seeds share one backbone; transferred attacks are scored on victim tokens.

    Tokens stay on CPU until needed. A T1 perturbation is also the undefended
    perturbation. T2 uses seed (s+1)%3, including when only a subset is evaluated.
    Every metric is compared with the *undefended* clean feature of the same image.
    """
    seeds, scenarios, attacks = list(seeds), list(scenarios), list(attacks)
    if (not seeds or len(set(seeds)) != len(seeds) or set(seeds) - {0, 1, 2}
            or not scenarios or set(scenarios) - set(SCENARIOS)
            or len(set(scenarios)) != len(scenarios) or batch_size < 1 or workers < 0
            or not attacks or len({a.name for a in attacks}) != len(attacks)
            or (limit is not None and not 1 <= limit <= len(dataset))):
        raise ValueError("Invalid evaluation seeds/scenarios/loader/budget")
    needed = set(seeds)
    if "t2" in scenarios:
        needed.update(surrogate_seed(seed) for seed in seeds)
    if needed - tokens.keys():
        raise ValueError(f"Missing A1 token seeds: {sorted(needed - tokens.keys())}")
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Evaluation output already exists; choose a new --output: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    count = len(dataset) if limit is None else limit
    subset = dataset if limit is None else Subset(dataset, range(limit))
    loader = DataLoader(subset, batch_size=batch_size, num_workers=workers, shuffle=False,
                        pin_memory=device.type == "cuda")
    metadata = {"schema": "feature_robustness_v1", "task": task, "model": model_name,
                "complete": False, "official": False, "seeds": seeds, "scenarios": scenarios,
                "n_images": count, "batch_size": batch_size, "precision": model.precision,
                "checkpointing": model.wrapper.gradient_checkpointing,
                "backbone_instances": 1, "attacks": [a.metadata() for a in attacks],
                "metric": "cosine(mean patches of evaluation model, undefended clean mean patches)",
                "t2_pairing": {str(s): surrogate_seed(s) for s in seeds},
                "data": getattr(dataset, "provenance", {}), "a1": provenance or {},
                "environment": environment(device)}
    write_json(destination / "metadata.json", metadata)
    code_files = sorted(Path(__file__).parent.glob("*.py"))
    metadata["code_sha256"] = hashlib.sha256(b"".join(p.read_bytes() for p in code_files)).hexdigest()
    columns = metric_columns(seeds, scenarios)
    summary = {}
    for attack in attacks:
        folder = destination / attack.name
        folder.mkdir()
        values = {key: [] for key in columns}
        with ((folder / "per_image.csv.tmp").open("w", newline="", encoding="utf-8") as out,
              (folder / "iterations.csv").open("w", newline="", encoding="utf-8") as trace):
            writer = csv.DictWriter(out, ["image_id"] + columns)
            writer.writeheader()
            log_fields = ["batch", "n", "scenario", "attacker_seed", "restart", "iteration",
                          "loss", "best_loss", "step_size", "token_grad_l2"]
            logs = csv.DictWriter(trace, log_fields)
            logs.writeheader()
            seen = []
            for batch, (images, ids) in enumerate(loader):
                images = images.to(device, non_blocking=True)
                with model.using(None), torch.no_grad():
                    target = model(images).detach()
                batch_values = {}

                def perturb(attacker, scenario):
                    # Common random starts across all strengths; T1/undefended
                    # use the same stream across seeds, matching a single attack.
                    rng_seed = 1_000_003 + int(ids[0]) * 101 + (0 if attacker is None else attacker + 1)
                    generator = torch.Generator(device=device).manual_seed(rng_seed)

                    def log(row):
                        logs.writerow({"batch": batch, "n": len(images), "scenario": scenario,
                                       "attacker_seed": attacker, **row})

                    with model.using(None if attacker is None else tokens[attacker]):
                        adv = feature_attack(model, images, attack, generator, log)
                    trace.flush()
                    return adv

                if "undefended" in scenarios or "t1" in scenarios:
                    adversarial = perturb(None, "undefended/t1")
                    if "undefended" in scenarios:
                        batch_values["undefended"] = score(model, adversarial, target, None)
                    if "t1" in scenarios:
                        for seed in seeds:
                            batch_values[f"t1_seed{seed}"] = score(model, adversarial, target, tokens[seed])
                    del adversarial
                # Cache only scalar scores, never extra models or adversarial
                # batches: G/H stay at a single backbone and one image per batch.
                attackers = set(seeds) if "t3" in scenarios else set()
                if "t2" in scenarios:
                    attackers.update(surrogate_seed(seed) for seed in seeds)
                for attacker in sorted(attackers):
                    adversarial = perturb(attacker, f"token_seed{attacker}")
                    if "t3" in scenarios and attacker in seeds:
                        batch_values[f"t3_seed{attacker}"] = score(model, adversarial, target, tokens[attacker])
                    if "t2" in scenarios:
                        for seed in seeds:
                            if surrogate_seed(seed) == attacker:
                                batch_values[f"t2_seed{seed}"] = score(model, adversarial, target, tokens[seed])
                    del adversarial
                for i, identity in enumerate(ids.tolist()):
                    writer.writerow({"image_id": identity, **{c: batch_values[c][i] for c in columns}})
                    seen.append(identity)
                for column in columns:
                    values[column].extend(batch_values[column])
                out.flush()
                if batch % 20 == 0:
                    print(f"{task.upper()} {model_name} {attack.name}: {len(seen)}/{count}", flush=True)
            if seen != list(range(1, count + 1)):
                raise ValueError("Evaluation must preserve E1 filename order without duplicates")
        (folder / "per_image.csv.tmp").replace(folder / "per_image.csv")
        metrics = {key: float(np.mean(value)) for key, value in values.items()}
        aggregates = {}
        for scenario in scenarios:
            names = ["undefended"] if scenario == "undefended" else [f"{scenario}_seed{s}" for s in seeds]
            means = [metrics[key] for key in names]
            aggregates[scenario] = {"mean": float(np.mean(means)), "n_seeds": len(means),
                                    "sd": float(np.std(means, ddof=1)) if len(means) > 1 else None}
        summary[attack.name] = {"per_seed": metrics, "aggregate": aggregates}
        write_json(folder / "summary.json", summary[attack.name])
    metadata.update(complete=True, official=bool(official and count == 10000 and set(seeds) == {0, 1, 2}
                                                and set(scenarios) == set(SCENARIOS)))
    write_json(destination / "summary.json", summary)
    write_json(destination / "metadata.json", metadata)
    return metadata
