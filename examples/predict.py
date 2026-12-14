import argparse
import json
from pathlib import Path

from moel import ElasticLoopModel


parser = argparse.ArgumentParser(description="Run standard-library MoEL inference")
parser.add_argument(
    "checkpoint", type=Path, nargs="?",
    default=Path(__file__).with_name("ordered-model.json"),
)
parser.add_argument("--trace", action="store_true")
args = parser.parse_args()
model = ElasticLoopModel.from_checkpoint(args.checkpoint)
batch = [[0.1] * model.config.inputs]
result = model.trace(batch) if args.trace else model.predict(batch)
print(json.dumps(result, indent=2))
