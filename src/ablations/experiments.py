"""Matched-budget training and evaluation in raw [0, 1] pixel space."""

import io
from contextlib import contextmanager
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ..models.dinov2 import DinoV2Robustifier
from ..models.lora_dinov2 import LoRADinoV2Wrapper
from .protocol import EVAL_PGD, EPS, LEARNING_RATE, MODEL, TRAIN_BATCH, TRAIN_PGD, write_csv


# The original ViT-B ablations used the pre-SDPA implementation and a one-block head.
ABLATION_REPO = "facebookresearch/dinov2:2302b6bf46953431b969155307b9bed152754069"


class Images(Dataset):
    def __init__(self, root, entries):
        self.root = root
        self.entries = entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        with Image.open(self.root / entry.path) as image:
            rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            pixels = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255)
        return pixels, entry.label, entry.image_id


def loader(root, entries, batch_size, workers, device, shuffle_seed=None):
    generator = torch.Generator().manual_seed(0 if shuffle_seed is None else shuffle_seed)
    return DataLoader(
        Images(root, entries), batch_size=batch_size, shuffle=shuffle_seed is not None,
        generator=generator, num_workers=workers, pin_memory=device.type == "cuda",
    )


def build_official_components(pretrained=True):
    # The ablation uses the single-layer probe, independent of the downstream setting.
    classifier = torch.hub.load(ABLATION_REPO, "dinov2_vitb14_lc", layers=1, pretrained=pretrained,
                                trust_repo=True, skip_validation=True)
    return classifier.backbone, classifier.linear_head


class ShallowVPT(DinoV2Robustifier):
    """Place a single set of prompts immediately after CLS in DINOv2-B."""

    def forward(self, x):
        sequence = self.model.prepare_tokens_with_masks(x)
        prompts = self.rtokens.expand(x.shape[0], -1, -1)
        sequence = torch.cat((sequence[:, :1], prompts, sequence[:, 1:]), dim=1)
        for block in self.model.blocks:
            sequence = block(sequence)
        sequence = self.model.norm(sequence)
        return torch.cat((sequence[:, :1], sequence[:, 1 + self.n_rtokens:]), dim=1)


def jpeg_bpda(x):
    compressed = []
    for image in x.detach().cpu():
        pixels = image.mul(255).clamp(0, 255).byte().permute(1, 2, 0).numpy()
        with io.BytesIO() as stream:
            Image.fromarray(pixels).save(stream, format="JPEG", quality=75)
            stream.seek(0)
            with Image.open(stream) as decoded:
                compressed.append(torch.from_numpy(np.array(decoded.convert("RGB"))))
    jpeg = torch.stack(compressed).permute(0, 3, 1, 2).to(x).div_(255)
    return jpeg + (x - x.detach())


class Defense(nn.Module):
    def __init__(self, backbone, head, kind):
        super().__init__()
        self.backbone, self.head, self.kind = backbone, head, kind
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        axis = torch.arange(-2, 3, dtype=torch.float32)
        gaussian = (-axis.square() / 2).softmax(dim=0)
        self.register_buffer("blur_kernel", torch.outer(gaussian, gaussian).repeat(3, 1, 1, 1))

    def features(self, images):
        if self.kind == "blur":
            images = F.conv2d(F.pad(images, (2, 2, 2, 2), mode="reflect"), self.blur_kernel, groups=3)
        elif self.kind == "jpeg":
            images = jpeg_bpda(images)
        return self.backbone((images - self.mean) / self.std)

    def forward(self, images):
        return self.logits(self.features(images))

    def logits(self, features):
        return self.head(torch.cat((features[:, 0], pool_patches(features)), dim=1))


def build_models(method, device):
    original, head = build_official_components()
    base = Defense(DinoV2Robustifier(MODEL, 0, backbone=original), head, "base")
    base.requires_grad_(False)
    kind = method.kind
    if kind == "base":
        base.to(device).eval()
        return base, base, []

    backbone = base.backbone
    if kind in {"rt", "a1", "vpt"}:
        wrapper = ShallowVPT if kind == "vpt" else DinoV2Robustifier
        backbone = wrapper(MODEL, method.kappa, True, backbone=original)
    elif kind == "lora":
        backbone = LoRADinoV2Wrapper("lora_dinov2_vitb14", backbone=original)
        # LoRA changes Q/V modules in-place. A separate reference keeps T1 and f(x) unmodified.
        original, _ = build_official_components()
        base.backbone.model = original.requires_grad_(False)
    elif kind == "fare":
        tuned, _ = build_official_components()
        backbone = DinoV2Robustifier(MODEL, 0, backbone=tuned)
    elif kind == "probe":
        head = nn.Linear(1536, 1000)
        head.load_state_dict(base.head.state_dict())
    victim = Defense(backbone, head, kind)
    base.to(device).eval()
    victim.requires_grad_(False).to(device).eval()
    params = []
    if method.train:
        if method.kappa:
            params = [victim.backbone.rtokens]
        elif kind == "lora":
            params = victim.backbone.get_trainable_parameters()
        else:
            params = list((victim.head if kind == "probe" else victim.backbone.model).parameters())
        for p in params:
            p.requires_grad_(True)
    return base, victim, params


def pool_patches(features):
    return features[:, 1:].mean(dim=1)


def feature_objective(model, target):
    def loss(images):
        return (1 - F.cosine_similarity(pool_patches(model.features(images)), target, dim=1)).mean()
    return loss


@contextmanager
def check_tokens(model):
    token = getattr(model.backbone, "rtokens", None)
    if token is None:
        yield None
        return
    before = token.requires_grad
    token.requires_grad_(True)
    try:
        yield token
    finally:
        token.requires_grad_(before)


def gradient_norm(grad, name):
    norm = grad.detach().flatten().norm()
    if not torch.isfinite(norm).item() or norm.item() == 0:
        raise RuntimeError(f"{name} gradient is zero or non-finite")
    return norm.item()


def pgd(images, objective, steps, alpha, rng, tokens=None):
    lower, upper = (images - EPS).clamp(0, 1), (images + EPS).clamp(0, 1)
    noise = torch.empty_like(images).uniform_(-EPS, EPS, generator=rng)
    adv = (images + noise).clamp(0, 1)
    token_norm = None
    for step in range(steps):
        with torch.enable_grad():
            adv = adv.detach().requires_grad_()
            loss = objective(adv)
            inputs = (adv, tokens) if step == 0 and tokens is not None else (adv,)
            grads = torch.autograd.grad(loss, inputs)
        if step == 0:
            gradient_norm(grads[0], "PGD input")
            if tokens is not None:
                token_norm = gradient_norm(grads[1], "PGD tokens")
        adv = (adv.detach() + alpha * grads[0].sign()).clamp(lower, upper)
    return adv, token_norm


def rng_for(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def train(method, base, victim, params, batches, device, seed, row_dir):
    optimizer = torch.optim.Adam(params, lr=LEARNING_RATE)
    rng = rng_for(device, seed)
    rows = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    for step, (x, labels, _) in enumerate(tqdm(batches, desc=f"Train {method.name}", mininterval=5), 1):
        x, labels = x.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.no_grad():
            target = pool_patches(base.features(x)) if method.objective != "ce" else None
        clean_loss, adv_loss, token_norm = None, None, None
        if method.objective == "ce":
            def ce(z):
                return F.cross_entropy(victim(z), labels)

            with check_tokens(victim) as tokens:
                adversarial, token_norm = pgd(x, ce, *TRAIN_PGD, rng, tokens)
            clean_loss, adv_loss = ce(x), ce(adversarial)
        else:
            align = feature_objective(victim, target)
            if method.objective != "adv":
                clean_loss = align(x)
            if method.objective != "inv":
                surrogate = victim if method.objective == "adaptive" else base
                with check_tokens(surrogate) as tokens:
                    adversarial, token_norm = pgd(x, feature_objective(surrogate, target), *TRAIN_PGD, rng, tokens)
                adv_loss = align(adversarial)
        loss = sum(value for value in (clean_loss, adv_loss) if value is not None)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        rows.append((
            step, loss.item(), clean_loss.item() if clean_loss is not None else "",
            adv_loss.item() if adv_loss is not None else "", token_norm,
        ))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - started
    peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    write_csv(row_dir / "training.csv", ("step", "loss", "clean_loss", "adv_loss", "pgd_token_grad_l2"), rows)
    return {"train_seconds": seconds, "train_steps": len(rows), "train_peak_bytes": peak_bytes}


def checkpoint_name(method):
    if method.kappa:
        return "rtokens.pt" if method.kind != "vpt" else "vpt_prompts.pt"
    return {"lora": "lora.pt", "fare": "backbone.pt", "probe": "probe.pt"}[method.kind]


def save_weights(path, method, model):
    tmp = path.with_suffix(".pt.tmp")
    if method.kappa:
        torch.save({"rtokens": model.backbone.rtokens.detach().cpu()}, tmp)
    elif method.kind == "lora":
        model.backbone.store_rtokens(tmp)
    else:
        layer = model.head if method.kind == "probe" else model.backbone.model
        torch.save(layer.state_dict(), tmp)
    tmp.replace(path)


def load_weights(path, method, model):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if method.kappa:
        token = state["rtokens"] if isinstance(state, dict) else state
        if token.ndim == 2:
            token = token.unsqueeze(0)
        target = model.backbone.rtokens
        if token.shape != target.shape or not token.is_floating_point() or not torch.isfinite(token).all():
            raise ValueError(f"{path}: expected finite floating-point RT of shape {tuple(target.shape)}")
        with torch.no_grad():
            target.copy_(token)
    elif method.kind == "lora":
        with torch.no_grad():
            for i, layer in enumerate(model.backbone.lora_layers):
                for key in ("A_q", "B_q", "A_v", "B_v"):
                    getattr(layer, key).copy_(state[f"{i}.{key}"])
    else:
        layer = model.head if method.kind == "probe" else model.backbone.model
        layer.load_state_dict(state)


def feature_metrics(base, victim, batches, device):
    rng_t1, rng_t3 = rng_for(device, 0), rng_for(device, 0)
    for x, _, ids in tqdm(batches, desc="E1 feature PGD", mininterval=5):
        x = x.to(device, non_blocking=True)
        with torch.no_grad():
            target = pool_patches(base.features(x))
            clean = F.cosine_similarity(pool_patches(victim.features(x)), target, dim=1)
        t1_x, _ = pgd(x, feature_objective(base, target), *EVAL_PGD, rng_t1)
        # The adversarial linear probe changes logits only. Its feature threat models coincide.
        if victim.kind in {"base", "probe"}:
            t3_x, token_norm = t1_x, None
        else:
            with check_tokens(victim) as tokens:
                t3_x, token_norm = pgd(x, feature_objective(victim, target), *EVAL_PGD, rng_t3, tokens)
        with torch.no_grad():
            score_t1 = F.cosine_similarity(pool_patches(victim.features(t1_x)), target, dim=1)
            score_t3 = score_t1 if t3_x is t1_x else F.cosine_similarity(
                pool_patches(victim.features(t3_x)), target, dim=1,
            )
        for values in zip(ids, clean.tolist(), score_t1.tolist(), score_t3.tolist()):
            yield (*values, token_norm)


@torch.no_grad()
def clean_metrics(model, batches, device):
    for x, labels, ids in tqdm(batches, desc="E-full top-1", mininterval=5):
        pred = model(x.to(device, non_blocking=True)).argmax(dim=1).tolist()
        yield from zip(ids, labels.tolist(), pred)


def autoattack_chunk(model, x, labels, ids, batch_size, seed, device, log_path, component_smoke=False):
    from autoattack import AutoAttack

    checks = []
    with check_tokens(model) as token:
        for inp, target in zip(x.split(batch_size), labels.split(batch_size)):
            inp = inp.to(device).detach().requires_grad_()
            loss = F.cross_entropy(model(inp), target.to(device))
            grads = torch.autograd.grad(loss, (inp, token) if token is not None else (inp,))
            gradient_norm(grads[0], "AutoAttack pre-check input")
            check = gradient_norm(grads[1], "AutoAttack pre-check tokens") if token is not None else None
            checks.extend([check] * len(inp))

    suite = AutoAttack(
        model, norm="Linf", eps=EPS, version="standard", seed=seed,
        device=str(device), log_path=str(log_path) if log_path else None,
    )
    if component_smoke:
        suite.attacks_to_run = ["apgd-ce"]
    x, labels = x.to(device), labels.to(device)
    x_adv, preds = suite.run_standard_evaluation(x, labels, bs=batch_size, return_labels=True)
    linf = (x_adv - x).flatten(1).abs().amax(dim=1)
    if not torch.isfinite(x_adv).all() or linf.max().item() > EPS + 1e-5:
        raise RuntimeError(f"AutoAttack exceeded L∞ budget: {linf.max().item()}")
    if x_adv.min().item() < -1e-6 or x_adv.max().item() > 1 + 1e-6:
        raise RuntimeError("AutoAttack returned pixels outside [0, 1]")
    return list(zip(ids, labels.tolist(), preds.tolist(), linf.tolist(), checks))
