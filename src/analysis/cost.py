"""B2: synchronized inference costs including preprocessing and merged LoRA."""
import csv
import gc
import io
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from src.data.transforms import normalize, unnormalize
from src.models.dinov2 import get_model
from src.common import (PROTOCOL, environment, load_trained, read_json,
                             seed_all, sync, write_json)
from src.data.imagenet import subset_from_manifest
from src.attacks.features import recipe_of


class Preprocessed(torch.nn.Module):
    def __init__(self, model, kind):
        super().__init__()
        self.model, self.kind = model, kind

    def forward(self, x):
        pixels = unnormalize(x).clamp(0, 1)
        if self.kind == "blur":
            pixels = TF.gaussian_blur(pixels, [5, 5], [1., 1.])
        elif self.kind == "jpeg":
            images = []
            for pixel in pixels:
                buffer = io.BytesIO()
                TF.to_pil_image(pixel.cpu()).save(buffer, format="JPEG", quality=75)
                buffer.seek(0)
                with Image.open(buffer) as image:
                    images.append(TF.to_tensor(image))
            pixels = torch.stack(images).to(x.device)
        return self.model(normalize(pixels))


def merge_lora(wrapper):
    """Fold Q/V deltas into Linear weights; return a backbone-only feature model."""
    for block in wrapper.backbone.blocks:
        layer = block.attn.qkv
        projection = layer._qkv
        d = projection.in_features
        with torch.no_grad():
            projection.weight[:d].add_((layer.A_q @ layer.B_q).T)
            projection.weight[2*d:].add_((layer.A_v @ layer.B_v).T)
        block.attn.qkv = projection

    class Features(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, x):
            features = self.backbone.forward_features(x)
            return torch.cat([features["x_norm_clstoken"].unsqueeze(1),
                              features["x_norm_patchtokens"]], dim=1)

    return Features(wrapper.backbone).eval()


def measure(model, batch, device, warmup, repeats, sequence=None):
    if warmup < 1 or repeats < 2:
        raise ValueError("Use at least one warmup and two timed repetitions")
    times = []
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            model(batch.to(device))
        sync(device)
        peak = 0 if device.type == "cuda" else None
        for i in range(repeats):
            if sequence is not None:
                indices = (torch.arange(len(batch)) + i * len(batch)) % len(sequence)
                current = sequence[indices].to(device)
            else:
                current = batch
            sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            model(current)
            sync(device)
            times.append(time.perf_counter() - start)
            if device.type == "cuda":
                peak = max(peak, torch.cuda.max_memory_allocated(device))
            del current
    return {"mean_seconds": float(np.mean(times)),
            "median_seconds": float(np.median(times)),
            "sd_seconds": float(np.std(times, ddof=1)),
            "peak_memory_bytes": peak,
            "throughput_images_s": len(batch) / float(np.mean(times))}


def run_cost(val_dataset, output, device, seeds=(0, 1, 2), warmup=10, repeats=1000,
             lora_path=None, lora_metadata=None):
    paper = Path(output) / "manifests/mechanism_paper.json"
    subset, manifest_hash = subset_from_manifest(val_dataset,
        paper if paper.exists() else Path(output) / "manifests/e1.json", "val", 1000 if paper.exists() else 10000)
    # Input transfer is excluded; JPEG's device roundtrip is included in forward.
    inputs = torch.stack([subset[i][0] for i in range(1000)])
    destination = Path(output) / "b2"
    if destination.exists():
        raise FileExistsError(f"B2 output already exists: {destination}")
    destination.mkdir(parents=True)
    metadata = {"protocol": PROTOCOL, "complete": False, "environment": environment(device),
                "manifest_sha256": manifest_hash, "seeds": list(seeds), "precision": "fp32",
                "warmup": warmup, "repeats": repeats, "image_size": [224, 224],
                "latency_statistic": "median", "measured_images": 1000,
                "timing": "wall clock with CUDA synchronization; inputs resident; preprocessing included",
                "training_time": "training loop including PGD and CSV flush; excludes setup and final checkpoint I/O",
                "memory": "torch.cuda.max_memory_allocated; CPU rows have null GPU memory",
                "blur": {"kernel": 5, "sigma": 1.}, "jpeg_quality": 75}
    write_json(destination / "metadata.json", metadata)
    rows = []
    for seed in seeds:
        for name in ("rt_k0", "rt_k1", "rt_k10", "rt_k50", "lora_merged", "jpeg", "blur"):
            seed_all(seed)
            row = {"method": name, "seed": seed, "status": "complete", "train_seconds": None}
            model = None
            try:
                if name.startswith("rt_k") and name != "rt_k0":
                    kappa = int(name[4:])
                    try:
                        model, trained = load_trained(output, "dinov2_vitb14", seed, kappa, device)
                    except FileNotFoundError:
                        if kappa == 10:
                            raise
                        from src.analysis.controls import _validate_tokens
                        control = Path(output) / "c1_controls" / f"seed{seed}" / f"k{kappa}"
                        trained = read_json(control / "metadata.json")
                        full = read_json(Path(output) / "a1/dinov2_vitb14" / f"seed{seed}" / "kappa10/metadata.json")
                        model = get_model(name="dinov2_vitb14", n_rtokens=kappa).to(device).eval()
                        _validate_tokens(control / "rtokens.pt", trained, f"k{kappa}", full, model.rtokens.shape[-1])
                        model.load_rtokens(control / "rtokens.pt", device)
                    row["train_seconds"] = trained.get("train_seconds")
                    row["training_recipe"] = recipe_of(trained)
                    row["train_peak_memory_bytes"] = trained.get("peak_memory_bytes")
                    if row["train_seconds"] is None:
                        row["status"] = "missing_training_time"
                elif name == "lora_merged":
                    if not lora_path:
                        raise FileNotFoundError("Pass --lora with the trained LoRA checkpoint (supports {seed})")
                    path = Path(str(lora_path).format(seed=seed))
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing LoRA checkpoint: {path}")
                    from src.models.lora_dinov2 import LoRADinoV2Wrapper
                    state = torch.load(path, map_location="cpu", weights_only=True)
                    rank = state["0.A_q"].shape[1]
                    row["lora_rank"] = rank
                    wrapper = LoRADinoV2Wrapper("lora_dinov2_vitb14", rank=rank).to(device).eval()
                    wrapper.load_lora(path, device)
                    # Check equivalence before measuring the merged model.
                    sample = inputs[:1].to(device)
                    with torch.inference_mode():
                        reference = wrapper(sample)
                        model = merge_lora(wrapper)
                        torch.testing.assert_close(model(sample), reference, atol=1e-4, rtol=1e-4)
                    del wrapper, reference, sample
                    row["checkpoint"] = str(path.resolve())
                    if lora_metadata:
                        lm = read_json(str(lora_metadata).format(seed=seed))
                        row["train_seconds"] = lm["train_seconds"]
                        row["train_peak_memory_bytes"] = lm.get("peak_memory_bytes")
                    else:
                        row["status"] = "missing_training_time"
                else:
                    model = get_model(name="dinov2_vitb14", n_rtokens=0).to(device).eval()
                    row["train_seconds"] = 0.
                    row["train_peak_memory_bytes"] = 0
                    if name in ("jpeg", "blur"):
                        model = Preprocessed(model, name)
                batch = inputs[:1]
                latency = measure(model, batch, device, warmup, repeats, sequence=inputs)
                del batch
                batch = inputs[:64]
                throughput = measure(model, batch, device, warmup, repeats, sequence=inputs)
                del batch
                row.update(latency_ms=latency["median_seconds"] * 1000,
                           latency_sd_ms=latency["sd_seconds"] * 1000,
                           throughput_images_s=throughput["throughput_images_s"],
                           peak_memory_bs1_bytes=latency["peak_memory_bytes"],
                           peak_memory_bs64_bytes=throughput["peak_memory_bytes"])
            except FileNotFoundError as error:
                row.update(status="missing_artifact", reason=str(error))
            finally:
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            rows.append(row)
            write_json(destination / "measurements.json", rows)
            print(f"B2 seed={seed} {name}: {row['status']}")
    columns = sorted(set().union(*(row.keys() for row in rows)))
    with (destination / "measurements.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for name in sorted({r["method"] for r in rows}):
        group = [r for r in rows if r["method"] == name]
        summary[name] = {}
        for field in ("latency_ms", "throughput_images_s", "peak_memory_bs1_bytes",
                      "peak_memory_bs64_bytes", "train_seconds", "train_peak_memory_bytes"):
            values = [r[field] for r in group if r.get(field) is not None]
            summary[name][field] = {"n": len(values), "mean": float(np.mean(values)) if values else None,
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
    metadata["complete"] = all(r["status"] == "complete" for r in rows) and set(seeds) == {0, 1, 2} and device.type == "cuda"
    metadata["paper_measurement_protocol_compliant"] = (metadata["complete"] and repeats >= 1000 and paper.exists()
        and "4090" in (metadata["environment"].get("gpu") or "")
        and all(r.get("lora_rank", 1) == 1 for r in rows))
    write_json(destination / "summary.json", summary)
    write_json(destination / "metadata.json", metadata)
    print(f"B2 saved to {destination}; complete={metadata['complete']}")
