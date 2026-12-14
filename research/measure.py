import argparse
import csv
from dataclasses import replace
import hashlib
import json
import platform
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns
import tracemalloc

import torch

from moel import ElasticLoopModel, ModelConfig
from moel.checkpoint import load_checkpoint
from moel.torch_backend import ElasticLoopModel as TorchModel

from examples.train_synthetic import nmse, ordered_teacher, sample


ROOT = Path(__file__).resolve().parents[1]


def counts(config):
    tokens, features = config.tokens, config.features
    width, hidden = config.width, config.feedforward
    state, outputs = config.inputs, config.outputs
    loops = len(config.loop_widths)
    attention = tokens * (2 * features * width + 4 * width**2 + 2 * width * hidden) + 2 * tokens**2 * width
    other = state * (state + loops**2 + 2 * loops + outputs)
    per_round = loops**2 * state + 2 * state * sum(config.loop_widths)
    trace_values = config.heads * tokens**2 + loops + loops**2 + config.rounds * loops * state + (loops + 1) * outputs
    return {
        "parameters": config.parameter_count,
        "macs": attention + other + config.rounds * per_round,
        "macs_per_round": per_round,
        "parameter_bytes_f32": 4 * config.parameter_count,
        "trace_bytes_f32": 4 * trace_values,
        "attention_scores_bytes_f32": 4 * config.heads * tokens**2,
        "loop_state_bytes_f32": 4 * loops * state,
    }


def torch_model(config, weights):
    model = TorchModel(config).eval()
    state = model.state_dict()
    model.load_state_dict({
        name: state[name].new_tensor(values).reshape(state[name].shape)
        for name, values in weights.items()
    })
    return model


def timings(call, repetitions):
    for _ in range(8):
        call()
    samples = []
    for _ in range(repetitions):
        start = perf_counter_ns()
        call()
        samples.append((perf_counter_ns() - start) / 1e6)
    return median(samples), quantiles(samples, n=100, method="inclusive")[94], samples


def reference_peak(call):
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def inference(config, weights, repetitions):
    for rounds in (1, 3, 6):
        candidate = replace(config, rounds=rounds)
        reference = ElasticLoopModel(candidate, weights)
        model = torch_model(candidate, weights)
        for size in (1, 8, 32):
            tensor = torch.linspace(-1, 1, size * config.inputs).reshape(size, config.inputs)
            vectors = tensor.tolist()
            for backend, call in (
                ("python", lambda: reference.predict(vectors)),
                ("torch_cpu", lambda: model.predict(tensor)),
            ):
                p50, p95, samples = timings(call, repetitions)
                yield {
                    "rounds": rounds,
                    "batch": size,
                    "backend": backend,
                    **counts(candidate),
                    "median_ms": p50,
                    "p95_ms": p95,
                    "python_alloc_peak_bytes": reference_peak(call) if backend == "python" else None,
                    "samples_ms": samples,
                }


def autograd(config, weights):
    tensor = torch.linspace(-1, 1, 32 * config.inputs).reshape(32, config.inputs)
    for rounds in (1, 3, 6):
        model = torch_model(replace(config, rounds=rounds), weights).train()
        saves = []

        def record(value):
            saves.append(value.numel() * value.element_size())
            return value

        model.zero_grad(set_to_none=True)
        with torch.autograd.graph.saved_tensors_hooks(record, lambda value: value):
            model(tensor).square().mean().backward()
        yield {"rounds": rounds, "batch": len(tensor), "saved_tensor_events": len(saves),
               "saved_tensor_payload_sum_bytes": sum(saves)}


def quality(config, weights):
    teacher = ordered_teacher(42107)
    datasets = {
        scale: sample(teacher, torch.Generator().manual_seed(92141), 4096, scale=scale)
        for scale in (0.75, 1.0, 1.5, 2.0)
    }
    conditions = {
        "trained": config,
        "one_round": replace(config, rounds=1),
        "six_rounds": replace(config, rounds=6),
        "no_messages": replace(config, message_scale=0),
        "uniform_gates": replace(config, gate_prior=1),
    }
    for name, candidate in conditions.items():
        model = torch_model(candidate, weights)
        for scale, dataset in datasets.items():
            yield {"condition": name, "state_scale": scale, "examples": len(dataset[0]), "nmse": nmse(model, dataset)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "examples/ordered-model.json")
    parser.add_argument("--out", type=Path, default=ROOT / "research/results")
    parser.add_argument("--repetitions", type=int, default=31)
    args = parser.parse_args()
    if args.repetitions < 2:
        parser.error("repetitions must be at least two")
    torch.set_num_threads(1)
    torch.manual_seed(2351)
    config, weights = load_checkpoint(args.checkpoint)
    if config.inputs != 12 or config.outputs != 8 or len(config.loop_widths) != 3:
        parser.error("the study requires the released three-loop ordered-task checkpoint")
    expected = sum(parameter.numel() for parameter in TorchModel(config).parameters())
    assert counts(config)["parameters"] == expected
    inference_rows = list(inference(config, weights, args.repetitions))
    autograd_rows = list(autograd(config, weights))
    quality_rows = list(quality(config, weights))
    args.out.mkdir(parents=True, exist_ok=True)
    result = {
        "metadata": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "warmup": 8,
            "repetitions": args.repetitions,
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "quality_teacher_seed": 42107,
            "quality_sample_seed": 92141,
            "energy_measurement": None,
        },
        "config": config.to_dict(),
        "inference": inference_rows,
        "autograd": autograd_rows,
        "quality": quality_rows,
    }
    (args.out / "study.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summaries = [{key: value for key, value in row.items() if key != "samples_ms"} for row in inference_rows]
    for name, rows in (("inference", summaries), ("autograd", autograd_rows), ("quality", quality_rows)):
        with (args.out / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
