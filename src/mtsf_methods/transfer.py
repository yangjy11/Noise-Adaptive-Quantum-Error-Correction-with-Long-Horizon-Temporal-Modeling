"""Target-domain fine-tuning with grouped AdamW learning rates."""

import math
import random

import torch

from .tasks import BatchLoss, TaskBatch, batch_loss


def parameter_groups(
    model: torch.nn.Module, lr: float, *, freeze_measurement_fusion: bool = True,
) -> list[dict]:
    """Build the learning-rate groups and optionally freeze measurement fusion."""
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")

    groups = {
        "input_projection": {"params": [], "lr": lr * 0.05},
        "s4_layers": {"params": [], "lr": lr * 0.10},
        "control_head": {"params": [], "lr": lr},
        "other": {"params": [], "lr": lr * 0.20},
    }
    for name, parameter in model.named_parameters():
        module = name.split(".", 1)[0]
        if freeze_measurement_fusion and module == "measurement_fusion":
            parameter.requires_grad_(False)
            parameter.grad = None
        if parameter.requires_grad:
            groups.get(module, groups["other"])["params"].append(parameter)
    return [group for group in groups.values() if group["params"]]


def finetune(
    model: torch.nn.Module, target: TaskBatch, loss_fn: BatchLoss, *,
    epochs: int, batch_size: int = 8, lr: float = 0.0003,
    seed: int = 42, freeze_measurement_fusion: bool = True,
) -> list[float]:
    """Fine-tune the model in place on target training samples.

    Returns one sample-weighted mean loss per epoch. The caller should evaluate
    separately on target samples held out from this batch.
    """
    if epochs < 1 or batch_size < 1 or len(target) == 0:
        raise ValueError("epochs, batch_size, and the target batch must be positive")
    groups = parameter_groups(model, lr, freeze_measurement_fusion=freeze_measurement_fusion)
    optimizer = torch.optim.AdamW(groups, lr=lr)
    model.train()
    history = []
    for epoch in range(1, epochs + 1):
        order = random.Random(seed + epoch).sample(range(len(target)), len(target))
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            batch = target.select(order[start:start + batch_size])
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, batch, loss_fn)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        history.append(total_loss / len(target))
    return history
