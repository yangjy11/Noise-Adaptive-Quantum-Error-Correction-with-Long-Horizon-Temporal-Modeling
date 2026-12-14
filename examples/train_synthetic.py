"""Run source FOMAML and target fine-tuning on generated regression tasks."""

import argparse
from copy import deepcopy
import random

import torch

from mtsf_methods import Episode, FOMAMLTrainer, MTSFPolicy, TaskBatch, finetune


def make_episode(generator, teacher, *, shift=0.0, support=8, query=8):
    inputs = torch.randn(support + query, 8, 4, generator=generator) + shift
    signals = 0.6 * inputs[..., 0] - 0.3 * inputs[..., 1]
    features = torch.cat((inputs.mean(1), inputs[:, -1], signals.mean(1, keepdim=True)), dim=1)
    offset = 0.05 * torch.randn(4, generator=generator)
    values = 0.5 * torch.tanh(features @ teacher + offset)
    targets = torch.complex(values[:, :2], values[:, 2:])
    batch = TaskBatch(inputs, signals, targets)
    return Episode(batch.select(range(support)), batch.select(range(support, support + query)))


def mse(predictions, batch):
    return (predictions - batch.targets).abs().square().mean()


@torch.no_grad()
def evaluate(model, batch):
    model.eval()
    return mse(model(batch.inputs, batch.measurements), batch).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--meta-steps", type=int, default=12)
    parser.add_argument("--transfer-epochs", type=int, default=8)
    args = parser.parse_args()
    if min(args.meta_steps, args.transfer_epochs) < 1:
        parser.error("meta steps and transfer epochs must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    episode_rng = random.Random(args.seed)
    teacher = torch.randn(9, 4, generator=generator) / 3
    policy = MTSFPolicy(d_model=16, n_layers=1, output_dim=2, dropout=0).to(args.device)
    source = [make_episode(generator, teacher) for _ in range(5)]
    trainer = FOMAMLTrainer(policy, mse, inner_lr=0.02, meta_lr=0.003)
    for _ in range(args.meta_steps):
        episode = episode_rng.choice(source)
        metrics = trainer.step(Episode(episode.support.to(args.device), episode.query.to(args.device)))
    print(f"Source meta-steps: {args.meta_steps}, last query MSE: {metrics['query_loss']:.6f}")

    target = make_episode(generator, teacher, shift=0.35, support=10, query=16)
    target_support = target.support.to(args.device)
    target_query = target.query.to(args.device)
    adapted = deepcopy(policy)
    before = evaluate(policy, target_query)
    history = finetune(
        adapted, target_support, mse, epochs=args.transfer_epochs,
        batch_size=4, lr=0.003, seed=args.seed,
    )
    after = evaluate(adapted, target_query)
    print(f"Target epochs: {args.transfer_epochs}, last training MSE: {history[-1]:.6f}")
    print(f"Held-out synthetic target MSE before/after adaptation: {before:.6f} / {after:.6f}")


if __name__ == "__main__":
    main()
