"""Fixed-budget pixel-space PGD and Auto-PGD with a per-image cosine loss.

Auto-PGD uses momentum, per-image oscillation/no-improvement checks, step-size
halving and rollback to the best point. It adapts steps, never the iteration budget.
No classifier, cross entropy, early stopping, or external AutoAttack is needed.
"""
import math
from dataclasses import asdict, dataclass

import torch
from torch.nn.functional import cosine_similarity


@dataclass(frozen=True)
class Attack:
    name: str
    algorithm: str = "pgd"
    steps: int = 30
    restarts: int = 1
    epsilon: float = 8 / 255
    alpha: float = 1 / 255

    def __post_init__(self):
        if (self.algorithm not in {"pgd", "apgd"} or self.steps < 1 or self.restarts < 1
                or not math.isfinite(self.epsilon) or not 0 < self.epsilon <= 1
                or not math.isfinite(self.alpha) or self.alpha <= 0):
            raise ValueError("Invalid feature attack algorithm/budget")

    def metadata(self):
        return {**asdict(self), "loss": "1 - cosine(mean patches, clean attacker mean patches)",
                "norm": "Linf", "early_stop": False, "selection": "per-image best iterate/restart",
                "apgd_initial_step": 2 * self.epsilon if self.algorithm == "apgd" else None,
                "apgd_rho": .75 if self.algorithm == "apgd" else None}


def a4_suite():
    return [Attack("pgd30x1"), Attack("pgd100x1", steps=100),
            Attack("pgd100x5", steps=100, restarts=5),
            Attack("apgd100x1", "apgd", steps=100),
            Attack("apgd100x1_eps1", "apgd", steps=100, epsilon=1.)]


def feature_attack(model, images, attack, generator, log=None):
    """Maximize cosine distance to the attacked model's own clean features.

    ``model`` maps raw [0,1] images to pooled features; optional ``attack_token``
    exposes its active token parameter for a gradient check at every restart.
    ``log`` streams batch means for every iteration (including initialization).
    Returned examples include the clean point in best-point selection.
    """
    images = images.detach().float()
    if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError("Feature attacks require finite pixels in [0, 1]")
    model.eval()
    with torch.no_grad():
        target = model(images).detach().float()
    lower, upper = (images - attack.epsilon).clamp(0, 1), (images + attack.epsilon).clamp(0, 1)

    def project(x):
        return x.maximum(lower).minimum(upper).detach()

    def value_grad(x, check=False):
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            losses = 1 - cosine_similarity(model(x).float(), target, dim=1)
            token = getattr(model, "attack_token", None)
            inputs = (x, token) if check and token is not None else (x,)
            gradients = torch.autograd.grad(losses.sum(), inputs)
        if not torch.isfinite(losses).all() or any(not torch.isfinite(g).all() for g in gradients):
            raise RuntimeError("Non-finite feature attack loss/gradient")
        token_norm = gradients[1].float().norm().item() if len(gradients) == 2 else None
        if token_norm is not None and token_norm <= 0:
            raise RuntimeError("Feature attack token gradient is zero; check the adaptive path")
        return losses.detach(), gradients[0].detach(), token_norm

    with torch.no_grad():
        best_loss = 1 - cosine_similarity(model(images).float(), target, dim=1)
    best = images.clone()
    shape = (-1,) + (1,) * (images.ndim - 1)
    for restart in range(attack.restarts):
        # Independent generators with the same seed make stronger PGD budgets
        # contain the 30x1/100x1 trajectories exactly.
        x = project(images + torch.empty_like(images).uniform_(
            -attack.epsilon, attack.epsilon, generator=generator))
        loss, grad, token_norm = value_grad(x, check=True)
        local_loss, local_x, local_grad = loss.clone(), x.clone(), grad.clone()
        previous = x.clone()
        step_size = images.new_full((len(images),) + (1,) * (images.ndim - 1),
                                    2 * attack.epsilon if attack.algorithm == "apgd" else attack.alpha)
        window = max(int(.22 * attack.steps), 1)
        minimum, decrement = max(int(.06 * attack.steps), 1), max(int(.03 * attack.steps), 1)
        checkpoint, since = local_loss.clone(), 0
        reduced_last = torch.zeros(len(images), dtype=torch.bool, device=images.device)
        history = [loss.clone()]

        def record(iteration, norm=None):
            nonlocal best_loss, best
            improved = loss > best_loss
            best = torch.where(improved.view(shape), x, best)
            best_loss = torch.maximum(best_loss, loss)
            if log:
                log({"restart": restart, "iteration": iteration,
                     "loss": loss.mean().item(), "best_loss": best_loss.mean().item(),
                     "step_size": step_size.mean().item(), "token_grad_l2": norm})

        record(0, token_norm)
        for iteration in range(1, attack.steps + 1):
            candidate = project(x + step_size * grad.sign())
            if attack.algorithm == "apgd" and iteration > 1:
                candidate = project(x + .75 * (candidate - x) + .25 * (x - previous))
            previous, x = x, candidate
            loss, grad, _ = value_grad(x)
            improved = loss > local_loss
            local_x = torch.where(improved.view(shape), x, local_x)
            local_grad = torch.where(improved.view(shape), grad, local_grad)
            local_loss = torch.maximum(local_loss, loss)
            history.append(loss.clone())
            record(iteration)
            since += 1
            if attack.algorithm == "apgd" and since == window:
                recent = torch.stack(history[-(window + 1):])
                oscillating = (recent[1:] > recent[:-1]).sum(0) <= .75 * window
                stagnant = (~reduced_last) & (local_loss <= checkpoint)
                reduce = oscillating | stagnant
                step_size = torch.where(reduce.view(shape), step_size / 2, step_size)
                x = torch.where(reduce.view(shape), local_x, x)
                grad = torch.where(reduce.view(shape), local_grad, grad)
                loss = torch.where(reduce, local_loss, loss)
                reduced_last, checkpoint = reduce, local_loss.clone()
                window, since = max(window - decrement, minimum), 0
    if ((best - images).abs().max() > attack.epsilon + 1e-6
            or not torch.isfinite(best).all() or best.min() < 0 or best.max() > 1):
        raise RuntimeError("Feature attack exceeded its pixel-space budget")
    return best.detach()
