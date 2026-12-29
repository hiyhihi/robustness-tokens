import hashlib
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch

DINOV2 = [f"dinov2_vit{size}14{suffix}" for suffix in ("", "_reg")
          for size in ("s", "b", "l", "g")]
DEIT3 = ["deit3_base_patch16_224", "deit3_large_patch16_224", "deit3_huge_patch14_224"]
MODELS = DINOV2 + DEIT3
PROTOCOL = "imagenet_train_revision_v1"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def device_for(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install CUDA PyTorch on a GPU host; "
                           "--device cpu is for debugging only.")
    return device


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def environment(device):
    return {"python": platform.python_version(), "torch": torch.__version__,
            "device": str(device), "gpu": torch.cuda.get_device_name(device)
            if device.type == "cuda" else None, "cuda": torch.version.cuda}


def run_dir(output, model, seed, kappa=10):
    return Path(output) / "a1" / model / f"seed{seed}" / f"kappa{kappa}"


def load_trained(output, model, seed=0, kappa=10, device="cpu"):
    from src.models.utils import get_model
    folder = run_dir(output, model, seed, kappa)
    meta = read_json(folder / "metadata.json")
    if (meta.get("protocol") != PROTOCOL or not meta.get("complete")
            or meta.get("model") != model or meta.get("seed") != seed
            or meta.get("kappa") != kappa):
        raise ValueError(f"Not a completed matching revision run: {folder}")
    expected_count = 2400 if model.startswith("deit3") else 800
    if meta.get("steps") != expected_count // 8 or meta.get("train_images") != expected_count:
        raise ValueError(f"Debug/partial training cannot be used for final metrics: {folder}")
    from src.attacks.features import training_protocol_matches
    if not training_protocol_matches(meta):
        raise ValueError(f"A1 source differs from required training math/parameters; old token is preserved: {folder}")
    family = "deit3" if model.startswith("deit3") else "dinov2"
    manifest = read_json(Path(output) / "manifests" / f"train_{family}_seed{seed}.json")
    if (manifest.get("split") != "train" or manifest.get("protocol") != PROTOCOL
            or len(manifest["indices"]) != expected_count
            or digest(manifest) != meta["manifest_sha256"]):
        raise ValueError(f"Training manifest mismatch: {folder}")
    token_path = folder / "rtokens.pt"
    if hashlib.sha256(token_path.read_bytes()).hexdigest() != meta["tokens_sha256"]:
        raise ValueError(f"Token checksum mismatch: {token_path}")
    wrapper = get_model(name=model, n_rtokens=kappa).to(device).eval()
    wrapper.load_rtokens(token_path, device=device)
    return wrapper, meta
