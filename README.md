# MTSF learning methods

This repository provides the S4-inspired sequence policy, first-order MAML
(FOMAML), and groupwise target-domain fine-tuning used in the MTSF study.
The example generates synthetic regression tensors in memory. Paper data,
checkpoints, experimental outputs, and the physical simulation are outside
this release.

## Quick start

With Python 3.10 or newer:

```bash
python -m pip install -e .
python examples/train_synthetic.py
```

Use `--device cuda` with a CUDA-enabled PyTorch installation. The example runs
source meta-training and target fine-tuning, then compares complex-vector
regression losses on a held-out synthetic target split. These are software
demonstration metrics.

## Modules

| File | Role |
| --- | --- |
| `src/mtsf_methods/model.py` | Input projection, measurement fusion, gated S4-inspired blocks, temporal pooling, and complex control head |
| `src/mtsf_methods/meta.py` | One support gradient step followed by a first-order query gradient update to the source initialization |
| `src/mtsf_methods/transfer.py` | Grouped AdamW fine-tuning with optional measurement fusion freezing |
| `src/mtsf_methods/tasks.py` | In-memory batches, optional per-sample metadata, and support/query episodes |
| `examples/train_synthetic.py` | Standalone source-to-target example |

## Training interface

```python
from copy import deepcopy
from mtsf_methods import Episode, FOMAMLTrainer, MTSFPolicy, finetune

def loss_fn(predictions, batch):
    return (predictions - batch.targets).abs().square().mean()

policy = MTSFPolicy()
trainer = FOMAMLTrainer(policy, loss_fn)
for support, query in source_batches:
    trainer.step(Episode(support, query))

adapted = deepcopy(policy)
finetune(adapted, target_training_batch, loss_fn, epochs=8)
```

Each batch is a `TaskBatch` with real input features of shape `[N,T,D]`,
real measurements of shape `[N,T]`, complex targets of shape `[N,O]`, and
optional metadata aligned by sample. Place the model and batches on the
same device. The caller supplies all splits and the loss function. A loss
callback receives both predictions and the original batch, including metadata
if supplied, and returns a differentiable real scalar tensor.

`MTSFPolicy` defaults to four blocks, a trailing window of eight samples, a
fixed temporal discretization step of 0.02, and 20 complex outputs. The
underlying `QuantumS4Model` also accepts full input sequences. For transfer,
the learning-rate multipliers are 0.05 for the input projection, 0.10 for the
S4 backbone, 1.00 for the control head, and 0.20 for other trainable parameters.
With the default freeze option, the measurement fusion parameters are fixed.

The source trainer takes already split episodes and leaves task-group sampling
to the caller. During transfer, `seed` controls the minibatch order. Set
`torch.manual_seed` to control initialization and dropout in your training
script. The study's physical objective, gate implementation, and evaluation
protocol are needed to reproduce the numerical results in the paper.
