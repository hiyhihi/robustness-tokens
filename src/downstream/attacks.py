"""Table 2 PGD-CE: l_inf eps=8/255 in pixel space, alpha=1/255, uniform random start,
pure cross-entropy, fixed number of steps, no early stop, no MSE term, no 8-bit quantization.
"""
import torch
import torch.nn.functional as F


def ce_loss(logits, target, ignore_index):
    """Mean CE over valid targets (pixels for segmentation); 0 if none are valid."""
    loss = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction="sum")
    valid = (target != ignore_index).sum().clamp_min(1)
    return loss / valid


def pgd_ce(model, x, y, eps=8 / 255, alpha=1 / 255, steps=30, ignore_index=-100,
           generator=None, tokens=None):
    """Untargeted PGD maximizing CE of ``model`` (a [0,1]-pixel model).

    If ``tokens`` is given (the attacked model's Robustness Tokens), the gradient
    w.r.t. the tokens is computed at every step and must be finite and non-zero:
    this is check (i) of Section 4.2 (the tokens are part of the attack graph).
    Returns (x_adv, log) with per-step mean loss and token-gradient norms.
    """
    if steps < 1 or alpha <= 0 or eps < 0:
        raise ValueError("Invalid PGD parameters")
    x = x.detach()
    noise = torch.rand(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    adv = (x + (2 * noise - 1) * eps).clamp(0, 1)
    losses, token_norms = [], []
    if tokens is not None:
        tokens = tokens.detach().requires_grad_(True)
        previous = model.tokens
        model.tokens = tokens
    try:
        for _ in range(steps):
            adv.requires_grad_(True)
            loss = ce_loss(model(adv), y, ignore_index)
            wrt = [adv] if tokens is None else [adv, tokens]
            grads = torch.autograd.grad(loss, wrt, allow_unused=True)
            if not torch.isfinite(grads[0]).all():
                raise RuntimeError("Non-finite input gradient in PGD-CE")
            if tokens is not None:
                norm = 0.0 if grads[1] is None else grads[1].norm().item()
                if not (norm > 0 and norm < float("inf")):
                    raise RuntimeError(f"Token gradient is zero/non-finite ({norm}); tokens not in attack graph")
                token_norms.append(norm)
            with torch.no_grad():
                adv = adv.detach() + alpha * grads[0].sign()
                adv = torch.min(torch.max(adv, x - eps), x + eps).clamp(0, 1)
            losses.append(loss.item())
    finally:
        if tokens is not None:
            model.tokens = previous
    return adv.detach(), {"loss": losses, "token_grad_norm": token_norms}


def token_gradient_norm(model, x, y, ignore_index=-100):
    """||dL/dR|| for the model's current tokens on (x, y); used to verify AutoAttack graphs."""
    tokens = model.tokens.detach().requires_grad_(True)
    previous, model.tokens = model.tokens, tokens
    try:
        x = x.detach().requires_grad_(True)
        loss = ce_loss(model(x), y, ignore_index)
        gx, gr = torch.autograd.grad(loss, [x, tokens], allow_unused=True)
    finally:
        model.tokens = previous
    return (0.0 if gr is None else gr.norm().item()), gx.norm().item()
