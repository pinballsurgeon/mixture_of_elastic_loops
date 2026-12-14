from dataclasses import replace
import json
from pathlib import Path

import torch

from moel import ModelConfig
from moel.torch_backend import ElasticLoopModel
from examples.train_synthetic import nmse, optimizer_groups, ordered_teacher, sample
from research.measure import counts


def main():
    torch.set_num_threads(1)
    base = ModelConfig()
    conditions = {
        "three_rounds": base,
        "one_round": replace(base, rounds=1),
        "no_messages": replace(base, message_scale=0),
        "uniform_gates": replace(base, gate_prior=1),
    }
    seeds = [42107, 42108, 42109, 42110, 42111]
    results = []
    for seed in seeds:
        teacher = ordered_teacher(seed)
        validation = sample(teacher, torch.Generator().manual_seed(seed + 101), 1024)
        test = {
            name: sample(teacher, torch.Generator().manual_seed(seed + offset), 4096, scale=scale)
            for name, offset, scale in (("standard", 201, 1.0), ("scaled", 202, 1.5))
        }
        for name, config in conditions.items():
            torch.manual_seed(seed)
            train_rng = torch.Generator().manual_seed(seed + 1)
            model = ElasticLoopModel(config)
            optimizer = torch.optim.Adam(optimizer_groups(model, [0.00075, 0.000375, 0.000375, 0.00075]))
            history = []
            best = float("inf")
            weights = None
            for phase in range(5):
                for epoch in range(5):
                    for _ in range(8):
                        batch, target = sample(teacher, train_rng, 128, phase, None if phase == 4 else 1.0)
                        optimizer.zero_grad(set_to_none=True)
                        (model(batch) - target).square().mean().backward()
                        optimizer.step()
                    score = nmse(model, validation)
                    history.append(score)
                    if phase == 4 and score < best:
                        best = score
                        weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
            model.load_state_dict(weights)
            results.append({
                "seed": seed, "condition": name, "config": config.to_dict(), **counts(config),
                "selected_validation_nmse": best, "validation": history,
                "test_nmse": {split: nmse(model, data) for split, data in test.items()},
            })
    metadata = {
        "seeds": seeds, "epochs_per_phase": 5, "phases": 5, "updates_per_epoch": 8, "batch": 128,
        "train_seed_offset": 1, "validation_seed_offset": 101, "test_seed_offsets": [201, 202],
        "validation_examples": 1024, "test_examples_per_split": 4096,
        "torch": torch.__version__, "rates": [0.00075, 0.000375, 0.000375, 0.00075],
        "selection": "minimum validation nmse in final phase",
    }
    path = Path(__file__).with_name("results") / "paired-training.json"
    path.write_text(json.dumps({"metadata": metadata, "runs": results}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
