import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from moel.torch_backend import ElasticLoopModel
from research.elastic_schedule import ElasticScheduleModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).with_name("results") / "elastic-model.json")
    parser.add_argument("--cue", type=float, nargs="+", default=[-0.8, 0.0, 0.8])
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = ElasticScheduleModel(ElasticLoopModel.from_checkpoint(args.checkpoint))
    features = torch.linspace(-0.6, 0.6, model.backbone.config.inputs - 1)
    inputs = torch.cat((features.expand(len(args.cue), -1), torch.tensor(args.cue)[:, None]), dim=1)
    with torch.no_grad():
        predictions = model(inputs).tolist()
        ids = model.schedule_ids(inputs).tolist()
    traces = []
    for cue, schedule_id, prediction in zip(args.cue, ids, predictions):
        schedule = model.schedules[schedule_id]
        traces.append({"cue": cue, "schedule": schedule_id, **asdict(schedule),
                       "counted_macs": schedule.macs(model.backbone.config), "prediction": prediction})
    print(json.dumps(traces, indent=2))


if __name__ == "__main__":
    main()
