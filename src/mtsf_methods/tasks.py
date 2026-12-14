"""In-memory tensors for support, query, and adaptation batches."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass
class TaskBatch:
    """A batch of sequences and complex regression targets.

    Shapes are inputs ``[N, T, D]``, measurements ``[N, T]``, and
    targets ``[N, O]``. Metadata, when supplied, follows the sample order.
    """

    inputs: torch.Tensor
    measurements: torch.Tensor
    targets: torch.Tensor
    metadata: list[dict] | None = None

    def __post_init__(self) -> None:
        tensors = (self.inputs, self.measurements, self.targets)
        if not all(isinstance(value, torch.Tensor) for value in tensors):
            raise TypeError("inputs, measurements and targets must be torch tensors")
        if self.inputs.ndim != 3 or min(self.inputs.shape[1:]) < 1:
            raise ValueError("inputs must have shape [N, T, D] with T and D positive")
        if self.measurements.shape != self.inputs.shape[:2]:
            raise ValueError("measurements must have shape [N, T] matching inputs")
        if self.targets.ndim != 2 or self.targets.shape[0] != len(self):
            raise ValueError("targets must have shape [N, O] matching inputs")
        if self.targets.shape[1] < 1:
            raise ValueError("targets must have at least one output")
        if not self.inputs.is_floating_point() or not self.measurements.is_floating_point():
            raise TypeError("inputs and measurements must have floating point dtypes")
        if not self.targets.is_complex():
            raise TypeError("targets must have a complex dtype")
        if len({value.device for value in tensors}) != 1:
            raise ValueError("all batch tensors must be on the same device")
        if self.metadata is not None:
            if not isinstance(self.metadata, list) or len(self.metadata) != len(self):
                raise ValueError("metadata must be a list with one dictionary per sample")
            if not all(isinstance(item, dict) for item in self.metadata):
                raise TypeError("metadata entries must be dictionaries")

    def __len__(self) -> int:
        return self.inputs.shape[0]

    def to(self, device: torch.device | str) -> TaskBatch:
        """Return a batch on ``device`` while preserving metadata order."""
        return TaskBatch(
            self.inputs.to(device),
            self.measurements.to(device),
            self.targets.to(device),
            self.metadata,
        )

    def select(self, indices: torch.Tensor | Sequence[int]) -> TaskBatch:
        """Select tensors and metadata with the same sample indices."""
        if isinstance(indices, torch.Tensor):
            if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
                raise ValueError("indices must be a one-dimensional integer tensor")
            selected = indices.to(device=self.inputs.device, dtype=torch.long)
            sample_ids = selected.detach().cpu().tolist()
        else:
            sample_ids = list(indices)
            if any(isinstance(index, bool) or not isinstance(index, int) for index in sample_ids):
                raise TypeError("indices must contain integers")
            selected = torch.tensor(sample_ids, dtype=torch.long, device=self.inputs.device)
        if any(index < 0 or index >= len(self) for index in sample_ids):
            raise IndexError("sample index is outside the batch")
        metadata = None if self.metadata is None else [self.metadata[index] for index in sample_ids]
        return TaskBatch(
            self.inputs.index_select(0, selected),
            self.measurements.index_select(0, selected),
            self.targets.index_select(0, selected),
            metadata,
        )


@dataclass
class Episode:
    """Support and query samples from one regression task."""

    support: TaskBatch
    query: TaskBatch


BatchLoss = Callable[[torch.Tensor, TaskBatch], torch.Tensor]


def batch_loss(model: torch.nn.Module, batch: TaskBatch, loss_fn: BatchLoss) -> torch.Tensor:
    if len(batch) == 0:
        raise ValueError("the objective needs a nonempty batch")
    loss = loss_fn(model(batch.inputs, batch.measurements), batch)
    if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not loss.is_floating_point():
        raise TypeError("loss_fn must return a real scalar tensor")
    if not torch.isfinite(loss).item():
        raise ValueError("loss_fn returned a nonfinite loss")
    return loss

