"""A1 token training and B4 local logs; one frozen backbone instance per run."""
import csv
import hashlib
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.common import (PROTOCOL, environment, read_json, run_dir, seed_all, sync, write_json)
from src.data.imagenet import subset_from_manifest
from src.attacks.features import recipe_of, similarity, training_attack, uniform_selection


def completed_log(path, steps):
    if not path.is_file():
        return False
    try:
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return ([int(row["step"]) for row in rows] == list(range(1, steps+1))
                and all(math.isfinite(float(row[key])) for row in rows for key in ("loss", "loss_inv", "loss_adv")))
    except (ValueError, KeyError):
        return False


def train_one(model_name, seed, kappa, train_dataset, output, device,
              workers=4, precision="fp32", steps=None, checkpointing=False, attack_steps=4,
              attack_lr=2 / 255, overwrite_run=False):
    from src.models.utils import get_model
    seed_all(seed)
    family = "deit3" if model_name.startswith("deit3") else "dinov2"
    count = 2400 if family == "deit3" else 800
    steps = steps if steps is not None else count // 8
    if steps < 1 or kappa < 1 or attack_steps < 1 or not 0 < attack_lr <= 1:
        raise ValueError("Training requires positive steps/kappa/attack_steps and attack_lr in (0, 1]")
    attack = {"steps": attack_steps, "lr": attack_lr, "eps": 8 / 255, "max_mse": None}
    attack.update(feature_pooling="mean_patch_excluding_cls", image_mse_weight=0)
    folder = run_dir(output, model_name, seed, kappa)
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This CUDA device does not support bf16")
    manifest = Path(output) / "manifests" / f"train_{family}_seed{seed}.json"
    subset, manifest_hash = subset_from_manifest(train_dataset, manifest, "train", count)
    if read_json(manifest).get("seed") != seed:
        raise ValueError("Train manifest seed differs from the requested seed")
    is_uniform = uniform_selection(train_dataset, read_json(manifest))
    if folder.exists() and any(folder.iterdir()):
        if overwrite_run:
            if folder.is_symlink() or not folder.resolve().is_relative_to(Path(output).resolve() / "a1"):
                raise ValueError(f"Refusing overwrite outside the A1 output tree: {folder}")
            for name in ("metadata.json", "metadata.json.tmp", "training.csv", "rtokens.pt", "last.ckpt"):
                if (folder / name).is_symlink():
                    raise ValueError(f"Refusing overwrite of a linked artifact: {folder / name}")
        meta_path = folder / "metadata.json"
        old = read_json(meta_path) if meta_path.exists() else {}
        requested = {"protocol": PROTOCOL, "model": model_name, "seed": seed,
                     "kappa": kappa, "steps": steps, "precision": precision,
                     "checkpointing": checkpointing, "manifest_sha256": manifest_hash,
                     "attack": attack, "cosine_dim": -1}
        tokens = folder / "rtokens.pt"
        if (old.get("complete") and recipe_of(old) == "paper" and all(old.get(k) == v for k, v in requested.items())
                and tokens.exists() and (folder / "last.ckpt").exists()
                and completed_log(folder / "training.csv", steps)
                and hashlib.sha256(tokens.read_bytes()).hexdigest() == old.get("tokens_sha256")):
            print(f"Skipping matching completed run: {folder}")
            return old
        if not overwrite_run:
            raise FileExistsError(f"Incomplete or conflicting run; use a fresh --output or --overwrite-run: {folder}")
        print(f"Replacing A1 run files in place (no backup): {folder}")
    model = get_model(name=model_name, n_rtokens=kappa).to(device).eval()
    # Backbone stays fixed, but input/token gradients can pass through its blocks.
    model.model.requires_grad_(False)
    model.gradient_checkpointing = checkpointing
    optim = torch.optim.Adam(model.get_trainable_parameters(), lr=1e-3)
    loader = DataLoader(subset, batch_size=8, shuffle=True, num_workers=workers,
                        generator=torch.Generator().manual_seed(seed),
                        pin_memory=device.type == "cuda")
    math_protocol = steps == count // 8 and attack_steps == 4 and abs(attack_lr-2/255) < 1e-12
    strict = is_uniform and math_protocol
    metadata = {"protocol": PROTOCOL, "recipe": "paper", "complete": False, "model": model_name,
                "official_a1": strict and kappa == 10, "paper_protocol_compliant": strict,
                "training_protocol_compliant": math_protocol,
                "task_budget_complete": steps == count // 8 and kappa == 10,
                "seed": seed, "kappa": kappa, "train_images": count,
                "steps": steps, "batch_size": 8, "optimizer": "Adam", "lr": 1e-3,
                "manifest": str(manifest.resolve()), "manifest_sha256": manifest_hash,
                "attack": attack, "cosine_dim": -1,
                "feature_pooling": "mean_patch_excluding_cls",
                "sampling_uniform": is_uniform,
                "sampling_note": read_json(manifest).get("source", {}).get("sampling", "local global random selection"),
                "precision": precision, "checkpointing": checkpointing,
                "environment": environment(device)}
    folder.mkdir(parents=True, exist_ok=overwrite_run)
    write_json(folder / "metadata.json", metadata)
    columns = ["step", "cos_inv", "cos_adv", "loss_inv", "loss_adv", "loss",
               "token_grad_norm", "elapsed_seconds"]
    sync(device)
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    step = 0
    with (folder / "training.csv").open("w", newline="", encoding="utf-8") as log:
        writer = csv.DictWriter(log, fieldnames=columns)
        writer.writeheader()
        while step < steps:
            for images, _ in loader:
                images = images.to(device)
                optim.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
                    model.enable_robust = False
                    adversarial = training_attack(model, images, attack)
                    with torch.no_grad():
                        target = model(images).detach().float()
                    model.enable_robust = True
                    inv = similarity(model(images), target).mean()
                    adv = similarity(model(adversarial), target).mean()
                    loss_inv, loss_adv = 1 - inv, 1 - adv
                    loss = loss_inv + loss_adv
                loss.backward()
                grad = model.rtokens.grad
                if grad is None or not torch.isfinite(grad).all() or not torch.isfinite(loss):
                    raise RuntimeError(f"Invalid token gradient/loss at step {step + 1}")
                if grad.norm().item() == 0:
                    raise RuntimeError(f"Zero token gradient at step {step + 1}")
                grad_norm = grad.norm().item()
                optim.step()
                step += 1
                sync(device)
                writer.writerow(dict(zip(columns, [step, inv.item(), adv.item(),
                    loss_inv.item(), loss_adv.item(), loss.item(), grad_norm,
                    time.perf_counter() - start])))
                log.flush()
                if step % 10 == 0 or step == steps:
                    print(f"{model_name} seed={seed} kappa={kappa}: {step}/{steps}, loss={loss.item():.5f}")
                if step >= steps:
                    break
    sync(device)
    metadata["train_seconds"] = time.perf_counter() - start
    metadata["peak_memory_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    model.store_rtokens(folder / "rtokens.pt")
    torch.save(model.state_dict(), folder / "last.ckpt")
    metadata["tokens_sha256"] = hashlib.sha256((folder / "rtokens.pt").read_bytes()).hexdigest()
    metadata["complete"] = True
    write_json(folder / "metadata.json", metadata)
    return metadata


def plot_curve(output, model="dinov2_vitb14", seed=0, smooth_window=1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.common import read_json
    folder = run_dir(output, model, seed)
    metadata = read_json(folder / "metadata.json")
    with (folder / "training.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if (metadata.get("protocol") != PROTOCOL or not metadata.get("complete")
            or seed != 0 or model != "dinov2_vitb14" or not completed_log(folder / "training.csv", 100)):
        raise ValueError("B4 requires a completed revision DINOv2-B seed0, exactly 100 steps")
    if not isinstance(smooth_window, int) or not 1 <= smooth_window <= len(rows):
        raise ValueError(f"smooth_window must be an integer from 1 to {len(rows)}")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    steps = [int(r["step"]) for r in rows]
    for column in ("loss_inv", "loss_adv", "loss"):
        values = [float(r[column]) for r in rows]
        if smooth_window == 1:
            ax.plot(steps, values, label=column)
        else:
            raw, = ax.plot(steps, values, alpha=0.2, linewidth=1, label="_nolegend_")
            # Trailing mean using complete windows only; no padding or extrapolation.
            means = [sum(values[i - smooth_window + 1:i + 1]) / smooth_window
                     for i in range(smooth_window - 1, len(values))]
            ax.plot(steps[smooth_window - 1:], means, color=raw.get_color(),
                    linewidth=1.8, label=column)
    ax.set(xlabel="Training step", ylabel="Loss (1 - cosine similarity)")
    if smooth_window > 1:
        ax.set_title(f"Trailing moving average: {smooth_window} steps; faint lines: raw", fontsize=10)
    ax.legend()
    fig.tight_layout()
    destination = Path(output) / "b4"
    destination.mkdir(exist_ok=True)
    filename = "training_curve" if smooth_window == 1 else f"training_curve_smooth_w{smooth_window}"
    fig.savefig(destination / f"{filename}.png", dpi=300)
    fig.savefig(destination / f"{filename}.pdf")
    write_json(destination / f"{filename}.json", {"source_csv": str((folder / "training.csv").resolve()),
        "source_csv_sha256": hashlib.sha256((folder / "training.csv").read_bytes()).hexdigest(),
        "tokens_sha256": metadata["tokens_sha256"], "recipe": recipe_of(metadata),
        "smooth_window": smooth_window, "seed": seed, "steps": 100})
    plt.close(fig)
    print(f"B4 curve saved to {destination / filename} (.png, .pdf)")
