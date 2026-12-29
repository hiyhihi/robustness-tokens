"""One Eq.1/2 implementation shared by A1 and C1."""
import math

import torch
from torch.nn.functional import cosine_similarity

from src.data.transforms import normalize, unnormalize


def pooled(model, images):
    return model(images)[:, 1:].float().mean(1)


def similarity(a, b):
    return cosine_similarity(a[:, 1:].float().mean(1), b[:, 1:].float().mean(1), dim=-1)


def feature_pgd(model, batch, steps=30, alpha=1/255, epsilon=8/255):
    if steps < 1 or not math.isfinite(alpha) or not math.isfinite(epsilon) or alpha <= 0 or epsilon < 0:
        raise ValueError("Invalid evaluation PGD parameters")
    model.eval()
    pixels = unnormalize(batch).detach()
    with torch.no_grad():
        target = pooled(model, batch).detach()
    adv = (pixels + torch.empty_like(pixels).uniform_(-epsilon, epsilon)).clamp(0, 1)
    for _ in range(steps):
        adv = adv.detach().requires_grad_(True)
        loss = cosine_similarity(pooled(model, normalize(adv)), target, dim=-1).mean()
        grad = torch.autograd.grad(loss, adv, only_inputs=True)[0]
        if not torch.isfinite(grad).all():
            raise RuntimeError("Feature PGD produced a non-finite input gradient")
        adv = pixels + (adv.detach() - alpha * grad.sign() - pixels).clamp(-epsilon, epsilon)
        adv = adv.clamp(0, 1)
    return normalize(adv.detach())


def recipe_of(metadata):
    # Old dim1 artifacts are explicitly legacy; never infer paper from step count.
    return metadata.get("recipe", "github" if metadata.get("cosine_dim") == 1 else "unknown")


def training_attack(model, images, attack):
    return feature_pgd(model, images, attack["steps"], attack["lr"], attack["eps"])


def training_protocol_matches(metadata):
    """Validate the training math/budget independently of the recorded selection."""
    attack = metadata.get("attack", {})
    count = 2400 if metadata.get("model", "").startswith("deit3") else 800
    return (recipe_of(metadata) == "paper" and metadata.get("steps") == count//8
            and metadata.get("train_images") == count and metadata.get("batch_size") == 8
            and metadata.get("optimizer") == "Adam" and metadata.get("lr") == 1e-3
            and metadata.get("feature_pooling") == "mean_patch_excluding_cls"
            and attack.get("image_mse_weight") == 0 and attack.get("max_mse") is None
            and attack.get("steps") == 4 and abs(attack.get("lr", -1)-2/255) < 1e-12
            and abs(attack.get("eps", -1)-8/255) < 1e-12)


def uniform_selection(dataset, manifest):
    source = manifest.get("source")
    if source:
        return source.get("sampling") == "uniform_global_rows_without_replacement_v1"
    indices = manifest["indices"]
    if len(dataset) == len(indices):
        return len(set(indices)) == len(dataset)
    # Local ImageFolder preparation uses a full-population permutation, never a buffer.
    expected = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(manifest["seed"])).tolist()[:len(indices)]
    return indices == expected
