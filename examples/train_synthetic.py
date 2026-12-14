import argparse
import json
import math
from pathlib import Path

import torch

from moel import ModelConfig
from moel.torch_backend import ElasticLoopModel


def ordered_teacher(seed):
    generator = torch.Generator().manual_seed(seed * 83 + 571)
    first, second, base = [torch.randn(8, 8, generator=generator) / 8**0.5 for _ in range(3)]

    def predict(batch):
        state, context = batch[:, :8], batch[:, 8:]
        a, b, c, d = context.split(1, dim=1)
        first_scale = 1 + 0.6 * (a + c)
        second_scale = 1 + 0.6 * (b + d)
        forward = (second_scale * ((first_scale * (state @ first.T)).tanh() @ second.T)).tanh()
        reverse = (first_scale * ((second_scale * (state @ second.T)).tanh() @ first.T)).tanh()
        order = (3 * (a - b + c - d)).sigmoid()
        return order * forward + (1 - order) * reverse + 0.1 * (state @ base.T)

    return predict


def sample(teacher, rng, size, signals=4, scale=1.0):
    batch = torch.randn(size, 12, generator=rng)
    batch[:, :8] *= torch.rand(size, 1, generator=rng) * 0.6 + 0.7 if scale is None else scale
    batch[:, 8:] = batch[:, 8:].tanh()
    batch[:, 8 + signals:] = 0
    return batch, teacher(batch)


def optimizer_groups(model, rates):
    loops = [
        [*up.parameters(), *down.parameters()]
        for up, down in zip(model.up, model.down)
    ]
    loop_ids = {id(param) for group in loops for param in group}
    remaining = [param for param in model.parameters() if id(param) not in loop_ids]
    return [{"params": group, "lr": rate} for group, rate in zip([*loops, remaining], rates, strict=True)]


@torch.no_grad()
def nmse(model, dataset):
    batch, target = dataset
    return ((model.predict(batch) - target).square().mean() / target.square().mean()).item()


def main():
    parser = argparse.ArgumentParser(description="train moel on a local ordered synthetic teacher")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int, default=42107)
    parser.add_argument("--epochs-per-phase", type=int, default=2)
    parser.add_argument("--updates-per-epoch", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rates", type=float, nargs="+")
    parser.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.999))
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    args = parser.parse_args()
    if any(value < 1 for value in (args.epochs_per_phase, args.updates_per_epoch, args.batch_size)):
        parser.error("training sizes must be positive")
    if not 0 <= args.seed <= (2**63 - 572) // 83:
        parser.error("seed must be in [0, (2**63 - 572) // 83]")
    try:
        config = ModelConfig(**json.loads(args.config.read_text(encoding="utf-8-sig"))) if args.config else ModelConfig()
    except (OSError, TypeError, ValueError) as error:
        parser.error(f"invalid model configuration: {error}")
    if config.inputs != 12 or config.outputs != 8:
        parser.error("the ordered teacher requires 12 input features and 8 outputs")
    count = len(config.loop_widths)
    rates = args.learning_rates if args.learning_rates is not None else [0.00075, *([0.000375] * (count - 1)), 0.00075]
    if len(rates) != count + 1 or any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        parser.error("provide one positive finite learning rate per loop followed by a shared rate")
    if any(not 0 <= beta < 1 for beta in args.betas):
        parser.error("adam betas must be in [0, 1)")
    if not math.isfinite(args.adam_eps) or args.adam_eps <= 0:
        parser.error("adam epsilon must be positive and finite")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight decay must be nonnegative and finite")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    generators = {
        split: torch.Generator().manual_seed(args.seed + offset)
        for offset, split in enumerate(("train", "validation", "test", "test_scaled"), 1)
    }
    teacher = ordered_teacher(args.seed)
    validation = sample(teacher, generators["validation"], 1024)
    model = ElasticLoopModel(config)
    optimizer = torch.optim.Adam(
        optimizer_groups(model, rates), betas=tuple(args.betas), eps=args.adam_eps, weight_decay=args.weight_decay,
    )
    best = float("inf")
    history = []
    for phase in range(5):
        for epoch in range(args.epochs_per_phase):
            for _ in range(args.updates_per_epoch):
                batch, target = sample(
                    teacher, generators["train"], args.batch_size, phase, None if phase == 4 else 1.0,
                )
                optimizer.zero_grad(set_to_none=True)
                (model(batch) - target).square().mean().backward()
                optimizer.step()
            score = nmse(model, validation)
            history.append({"phase": phase, "epoch": epoch + 1, "validation_nmse": score})
            if phase == 4 and score < best:
                best = score
                model.save_checkpoint(args.checkpoint)
    selected = ElasticLoopModel.from_checkpoint(args.checkpoint)
    record = {
        "seed": args.seed,
        "split_seeds": {name: rng.initial_seed() for name, rng in generators.items()},
        "torch": torch.__version__,
        "parameter_count": model.config.parameter_count,
        "config": model.config.to_dict(),
        "batch_size": args.batch_size,
        "updates_per_epoch": args.updates_per_epoch,
        "epochs_per_phase": args.epochs_per_phase,
        "optimizer": "Adam",
        "optimizer_group_rates": dict(zip([*(f"loop_{i + 1}" for i in range(count)), "shared"], rates, strict=True)),
        "adam_betas": args.betas,
        "adam_epsilon": args.adam_eps,
        "weight_decay": args.weight_decay,
        "selected_validation_nmse": best,
        "history": history,
        "test_nmse": {
            "standard": nmse(selected, sample(teacher, generators["test"], 4096)),
            "scaled_1.5": nmse(selected, sample(teacher, generators["test_scaled"], 4096, scale=1.5)),
        },
    }
    manifest = args.checkpoint.with_suffix(args.checkpoint.suffix + ".manifest.json")
    manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"checkpoint": str(args.checkpoint), "test_nmse": record["test_nmse"]}))


if __name__ == "__main__":
    main()
