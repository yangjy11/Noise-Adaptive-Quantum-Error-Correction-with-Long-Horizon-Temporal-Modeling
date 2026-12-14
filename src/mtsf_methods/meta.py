"""One support update and one first-order query update per source episode."""

from copy import deepcopy
import math

import torch

from .tasks import BatchLoss, Episode, batch_loss


class FOMAMLTrainer:
    """Train a source initialization from caller-provided support/query batches."""

    def __init__(
        self, model: torch.nn.Module, loss_fn: BatchLoss, *,
        inner_lr: float = 0.005, meta_lr: float = 0.0003,
    ):
        if any(not math.isfinite(lr) or lr <= 0 for lr in (inner_lr, meta_lr)):
            raise ValueError("inner_lr and meta_lr must be finite and positive")
        self.model = model
        self.loss_fn = loss_fn
        self.inner_lr = inner_lr
        self.parameters = tuple(p for p in model.parameters() if p.requires_grad)
        self.optimizer = torch.optim.AdamW(self.parameters, lr=meta_lr)

    def step(self, episode: Episode) -> dict[str, float]:
        """Apply an in-place meta-update and return support and query losses."""
        self.model.train()
        fast_model = deepcopy(self.model)
        fast_parameters = tuple(p for p in fast_model.parameters() if p.requires_grad)
        support_loss = batch_loss(fast_model, episode.support, self.loss_fn)
        support_gradients = torch.autograd.grad(support_loss, fast_parameters, allow_unused=True)
        with torch.no_grad():
            for parameter, gradient in zip(fast_parameters, support_gradients):
                if gradient is not None:
                    parameter.add_(gradient, alpha=-self.inner_lr)

        query_loss = batch_loss(fast_model, episode.query, self.loss_fn)
        query_gradients = torch.autograd.grad(query_loss, fast_parameters, allow_unused=True)
        self.optimizer.zero_grad(set_to_none=True)
        for parameter, gradient in zip(self.parameters, query_gradients):
            parameter.grad = gradient
        self.optimizer.step()
        return {"support_loss": support_loss.item(), "query_loss": query_loss.item()}
