"""Prepare only token controls required by C1; never overwrite A1 or A5 runs."""
import csv
import hashlib
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.common import digest, read_json, seed_all, sync, write_json
from src.data.imagenet import subset_from_manifest
from src.attacks.features import recipe_of, similarity, training_attack, training_protocol_matches

CONFIGS = {"undefended": (0, "none"), "k1": (1, "full"), "full": (10, "full"),
           "k20": (20, "full"), "k50": (50, "full"), "random": (10, "random"),
           "inv_only": (10, "inv"), "adv_only": (10, "adv")}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def use_tokens(model, tokens):
    original, count, enabled = model.rtokens, model.n_rtokens, model.enable_robust
    try:
        if tokens is None:
            model.n_rtokens, model.enable_robust = 0, False
        else:
            model.rtokens = torch.nn.Parameter(tokens.to(original.device).clone())
            model.n_rtokens, model.enable_robust = tokens.shape[1], True
        yield
    finally:
        model.rtokens, model.n_rtokens, model.enable_robust = original, count, enabled


def _validate_tokens(path, meta, name, full_meta, dimension):
    kappa, objective = CONFIGS[name]
    if (not meta.get("complete") or meta.get("seed") != full_meta["seed"]
            or meta.get("model") != "dinov2_vitb14" or meta.get("kappa") != kappa
            or meta.get("manifest_sha256") != full_meta["manifest_sha256"]
            or meta.get("objective", "full") != objective
            or (objective != "random" and (meta.get("steps") != 100 or meta.get("train_images") != 800))
            or meta.get("tokens_sha256") != file_hash(path)):
        raise ValueError(f"Control {name}: metadata/token/source mismatch")
    if objective not in ("random", "none"):
        if recipe_of(meta) != recipe_of(full_meta):
            raise ValueError(f"Control {name}: paper/GitHub recipe differs from A1")
        for key in ("attack", "cosine_dim", "precision", "batch_size", "optimizer", "lr"):
            if meta.get(key) != full_meta.get(key):
                raise ValueError(f"Control {name}: {key} differs from A1 full training")
    tokens = torch.load(path, map_location="cpu", weights_only=True)["rtokens"].detach()
    if tokens.shape != (1, kappa, dimension) or not torch.isfinite(tokens).all():
        raise ValueError(f"Invalid {name} token tensor shape/values")
    return tokens


def controls(model, full_meta, output, seed, train_dataset=None, workers=0,
             prepare=False, external=None, device="cuda"):
    """External JSON: config -> {tokens: path, metadata: path}; paths relative to JSON."""
    output = Path(output)
    full = model.rtokens.detach().cpu().clone()
    result = {"undefended": None, "full": full}
    provenance = {"undefended": {"kappa": 0}, "full": {"tokens_sha256": full_meta["tokens_sha256"],
                                                            "training": full_meta}}
    supplied, base = {}, None
    if external:
        base = Path(external).resolve().parent
        supplied = read_json(Path(external))
        if set(supplied) - (set(CONFIGS) - {"undefended", "full"}):
            raise ValueError("Unknown control names in --c1-configs")
    manifest = output / "manifests" / f"train_dinov2_seed{seed}.json"
    # Reuse exact A1 training objective; evaluation is separately defined in C1.
    if not training_protocol_matches(full_meta):
        raise ValueError("C1 controls require corrected A1 loss/PGD parameters; sampling is recorded separately")
    if prepare and (full_meta.get("precision") != "fp32"
                    or full_meta["attack"].get("steps") != 4
                    or full_meta.get("batch_size") != 8 or full_meta.get("lr") != 1e-3):
        raise ValueError("Automatic controls require fp32 A1, 4-step PGD, batch8/lr1e-3")
    subset = None
    missing = []
    for name, (kappa, objective) in CONFIGS.items():
        if name in result:
            continue
        folder = output / "c1_controls" / f"seed{seed}" / name
        if name in supplied:
            token_path = base / supplied[name]["tokens"]
            meta_path = base / supplied[name]["metadata"]
        else:
            token_path, meta_path = folder / "rtokens.pt", folder / "metadata.json"
            # Reuse existing A1 kappa runs, if present, before training any new control.
            existing = output / "a1/dinov2_vitb14" / f"seed{seed}" / f"kappa{kappa}"
            if objective == "full" and (existing / "metadata.json").exists():
                token_path, meta_path = existing / "rtokens.pt", existing / "metadata.json"
        restart = False
        if meta_path.exists() and prepare and name not in supplied and meta_path.parent == folder:
            old = read_json(meta_path)
            restart = not old.get("complete")
            if restart and (old.get("source_a1_tokens_sha256") != full_meta["tokens_sha256"]
                            or old.get("manifest_sha256") != full_meta["manifest_sha256"]
                            or old.get("objective") != objective or old.get("kappa") != kappa):
                raise ValueError(f"Partial control {name} has a different source; inspect it before replacing")
        if meta_path.exists() and not restart:
            meta = read_json(meta_path)
            result[name] = _validate_tokens(token_path, meta, name, full_meta, full.shape[-1])
            provenance[name] = {"metadata": str(meta_path.resolve()), "tokens": str(token_path.resolve()),
                                "tokens_sha256": file_hash(token_path), "training": meta}
            continue
        if not prepare or name in supplied:
            missing.append(name)
            continue
        if objective != "random" and train_dataset is None:
            raise ValueError("Missing train cache: pass --c1-train-cache or provide --c1-configs")
        folder.mkdir(parents=True, exist_ok=True)
        seed_all(seed)
        tokens = torch.randn(1, kappa, full.shape[-1]) * .01
        metadata = {**full_meta, "complete": False, "kappa": kappa, "objective": objective,
                    "steps": 0 if objective == "random" else 100,
                    "train_images": 0 if objective == "random" else 800,
                    "source_a1_tokens_sha256": full_meta["tokens_sha256"],
                    "note": "C1 control; matches recorded A1 recipe; not full-E1 A5 evaluation"}
        metadata.pop("tokens_sha256", None)
        metadata.pop("train_seconds", None)
        metadata.pop("peak_memory_bytes", None)
        metadata.pop("official_a1", None)
        write_json(meta_path, metadata)
        with use_tokens(model, tokens):
            if objective != "random":
                if subset is None:
                    subset, manifest_hash = subset_from_manifest(train_dataset, manifest, "train", 800)
                    if manifest_hash != full_meta["manifest_sha256"]:
                        raise ValueError("C1 control train manifest differs from A1")
                loader = DataLoader(subset, batch_size=8, shuffle=True, num_workers=workers,
                                    generator=torch.Generator().manual_seed(seed))
                optimizer = torch.optim.Adam([model.rtokens], lr=1e-3)
                sync(torch.device(device))
                started = time.perf_counter()
                if torch.device(device).type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                with (folder / "training.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, ["step", "loss_inv", "loss_adv", "loss"])
                    writer.writeheader()
                    for step, (images, _) in enumerate(loader, 1):
                        images = images.to(device)
                        optimizer.zero_grad(set_to_none=True)
                        model.enable_robust = False
                        adv = training_attack(model, images, full_meta["attack"]) if objective != "inv" else None
                        with torch.no_grad():
                            target = model(images).float().detach()
                        model.enable_robust = True
                        inv = 1 - similarity(model(images), target).mean() if objective != "adv" else images.new_zeros(())
                        adv_loss = 1 - similarity(model(adv), target).mean() if adv is not None else images.new_zeros(())
                        loss = inv + adv_loss
                        loss.backward()
                        if not torch.isfinite(loss) or model.rtokens.grad is None or not torch.isfinite(model.rtokens.grad).all():
                            raise RuntimeError(f"Invalid C1 control gradient: {name} step {step}")
                        optimizer.step()
                        writer.writerow({"step": step, "loss_inv": inv.item(), "loss_adv": adv_loss.item(), "loss": loss.item()})
                        f.flush()
                        if step % 10 == 0:
                            print(f"C1 control seed={seed} {name}: {step}/100", flush=True)
                    if step != 100:
                        raise ValueError("C1 control train budget must be exactly 100 steps")
                sync(torch.device(device))
                metadata["train_seconds"] = time.perf_counter() - started
                metadata["peak_memory_bytes"] = torch.cuda.max_memory_allocated(device) if torch.device(device).type == "cuda" else None
                metadata["timing_definition"] = "own control training loop including PGD/logging; excludes checkpoint save"
            else:
                metadata.update(train_seconds=0., peak_memory_bytes=0, timing_definition="frozen random: no training")
            torch.save({"rtokens": model.rtokens.detach().cpu()}, token_path)
        metadata.update(complete=True, tokens_sha256=file_hash(token_path))
        write_json(meta_path, metadata)
        result[name] = _validate_tokens(token_path, metadata, name, full_meta, full.shape[-1])
        provenance[name] = {"metadata": str(meta_path.resolve()), "tokens": str(token_path.resolve()),
                            "tokens_sha256": file_hash(token_path), "training": metadata}
    if missing:
        raise ValueError(f"Missing C1 Table8 controls: {', '.join(missing)}. Use --prepare-controls or --c1-configs JSON. A1 is unchanged.")
    return {name: result[name] for name in CONFIGS}, provenance
