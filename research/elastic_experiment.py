import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from examples.train_synthetic import optimizer_groups, ordered_teacher, sample
from moel.torch_backend import ElasticLoopModel
from research.elastic_schedule import ElasticScheduleModel, SCHEDULES, Schedule


ROOT = Path(__file__).resolve().parents[1]
MAC_CONTROL = Schedule((4, 8, 12), (3, 3, 3), SCHEDULES[-1].senders)


def dataset(teacher, rng, size, *, single_tier=False):
    inputs, _ = sample(teacher, rng, size)
    levels = torch.randint(0, 3, (1 if single_tier else size,), generator=rng).expand(size)
    jitter = torch.rand(size, generator=rng) * 0.2 - 0.1
    inputs[:, -1] = (levels - 1) * 0.8 + jitter
    easy = 0.25 * inputs[:, :8]
    blend = levels[:, None] * 0.5
    targets = (1 - blend) * easy + blend * teacher(inputs)
    return inputs, targets, levels


@torch.no_grad()
def evaluate(model, data, forced):
    inputs, targets, levels = data
    predictions = model(inputs, forced_schedule=forced)
    squared = (predictions - targets).square()
    overall = (squared.mean() / targets.square().mean()).item()
    by_tier = {
        str(i): (squared[levels == i].mean() / targets[levels == i].square().mean()).item()
        for i in range(3)
    }
    ids = model.schedule_ids(inputs) if forced is None else torch.full_like(levels, forced)
    config = model.backbone.config
    macs = tuple(schedule.macs(config) for schedule in model.schedules)
    mean_macs = sum((ids == i).sum().item() * cost for i, cost in enumerate(macs)) / len(ids)
    return {"nmse": overall, "tier_nmse": by_tier, "mean_macs": mean_macs}


@torch.no_grad()
def latency(model, inputs, forced):
    for _ in range(8):
        model(inputs, forced_schedule=forced)
    samples = []
    for _ in range(40):
        start = perf_counter_ns()
        model(inputs, forced_schedule=forced)
        samples.append((perf_counter_ns() - start) / 1e6)
    return median(samples)


def tier_rates(rates):
    workloads = [[width * rounds for width, rounds in zip(s.widths, s.rounds)] for s in SCHEDULES]
    averages = [sum(values) / len(workloads) for values in zip(*workloads)]
    return [[rate * (0.5 + 0.5 * work / average) for rate, work, average in zip(rates, tier, averages)]
            + [rates[-1]] for tier in workloads]


def tune(checkpoint, teacher, seed, updates, test, validation, forced, rates, *,
         single_tier=False, scale_lr=False, mac_control=False):
    backbone = ElasticLoopModel.from_checkpoint(checkpoint)
    model = (ElasticScheduleModel(backbone, (MAC_CONTROL,), thresholds=()) if mac_control
             else ElasticScheduleModel(backbone))
    rng = torch.Generator().manual_seed(seed + 1)
    optimizer = torch.optim.Adam(optimizer_groups(model.backbone, rates))
    initial = evaluate(model, validation, forced)
    best = initial["nmse"]
    selected = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
    selected_step = 0
    schedule_rates = tier_rates(rates) if scale_lr else None
    for step in range(1, updates + 1):
        inputs, targets, levels = dataset(teacher, rng, 128, single_tier=single_tier)
        if schedule_rates:
            for group, rate in zip(optimizer.param_groups, schedule_rates[levels[0].item()]):
                group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        predictions = model(inputs, forced_schedule=forced)
        (predictions - targets).square().mean().backward()
        optimizer.step()
        if step % 50 == 0 or step == updates:
            score = evaluate(model, validation, forced)["nmse"]
            if score < best:
                best = score
                selected_step = step
                selected = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
    model.load_state_dict(selected)
    return model, {
        "test": evaluate(model, test, forced),
        "initial_validation": initial,
        "selected_validation_nmse": best,
        "selected_update": selected_step,
        "rates": rates,
        "rates_by_tier": schedule_rates,
        "median_cpu_ms_batch1": latency(model, test[0][:1], forced),
        "median_cpu_ms_batch128": latency(model, test[0][:128], forced),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "examples/ordered-model.json")
    parser.add_argument("--output", type=Path, default=ROOT / "research/results/elastic-schedule.json")
    parser.add_argument("--export", type=Path)
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42107, 42108, 42109])
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--lr-study", action="store_true")
    study.add_argument("--mac-control", action="store_true")
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("updates must be positive")
    if args.export and (args.lr_study or args.mac_control):
        parser.error("export is available for the main elastic run only")
    torch.set_num_threads(1)
    torch.manual_seed(42107)
    conditions = {
        "elastic": (None, [0.00075, 0.000375, 0.000375, 0.00075]),
        "fixed_full": (2, [0.00075, 0.000375, 0.000375, 0.00075]),
        "fixed_small": (0, [0.00075, 0.000375, 0.000375, 0.00075]),
        "elastic_equal_lr": (None, [0.0005625] * 4),
    }
    if args.lr_study:
        rates = conditions["elastic"][1]
        conditions = {"fixed_loop_rates": (None, rates), "tier_scaled_rates": (None, rates)}
    if args.mac_control:
        conditions = {"fixed_mac_matched": (0, conditions["elastic"][1])}
    rows = []
    for seed in args.seeds:
        teacher = ordered_teacher(seed)
        test = dataset(teacher, torch.Generator().manual_seed(seed + 813), 4096)
        validation = dataset(teacher, torch.Generator().manual_seed(seed + 811), 1024)
        for name, (forced, rates) in conditions.items():
            model, record = tune(
                args.checkpoint, teacher, seed, args.updates, test, validation, forced, rates,
                single_tier=args.lr_study, scale_lr=name == "tier_scaled_rates", mac_control=args.mac_control,
            )
            rows.append({"seed": seed, "condition": name, **record})
            print(seed, name, record["test"], flush=True)
            if args.export and seed == args.seeds[0] and name == "elastic":
                model.backbone.save_checkpoint(args.export)
    output = {
        "source_checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "torch": torch.__version__, "cpu_threads": 1, "updates": args.updates,
        "seeds": args.seeds, "batch_size": 128, "validation_size": 1024, "test_size": 4096,
        "single_tier_training_batches": args.lr_study,
        "cue_index": -1,
        "thresholds": [] if args.mac_control else [-0.4, 0.4],
        "schedules": [asdict(s) for s in ((MAC_CONTROL,) if args.mac_control else SCHEDULES)],
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
