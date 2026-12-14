import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import ModelConfig

_MAX_BYTES = 8 * 1024 * 1024
_MAX_WEIGHT = 1e6


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint field {key!r}")
        result[key] = value
    return result


def validate_weights(config, weights):
    shapes = config.parameter_shapes()
    if not isinstance(weights, dict) or weights.keys() != shapes.keys():
        raise ValueError("checkpoint parameter names must match the model configuration")
    validated = {}
    for name, shape in shapes.items():
        values = weights[name]
        if not isinstance(values, (list, tuple)) or len(values) != math.prod(shape):
            raise ValueError(f"{name} requires {math.prod(shape)} flattened values")
        if any(type(value) not in (float, int) or not -_MAX_WEIGHT <= value <= _MAX_WEIGHT for value in values):
            raise ValueError(f"{name} contains invalid weight values")
        validated[name] = tuple(map(float, values))
    return validated


def load_checkpoint(path):
    with Path(path).open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("checkpoint exceeds 8 MiB")
    try:
        checkpoint = json.loads(data, object_pairs_hook=_pairs)
        if not isinstance(checkpoint, dict) or checkpoint.keys() != {"version", "config", "weights"}:
            raise ValueError("checkpoint fields must be version, config, and weights")
        if type(checkpoint["version"]) is not int or checkpoint["version"] != 1:
            raise ValueError("unsupported checkpoint version")
        config = ModelConfig(**checkpoint["config"])
        return config, validate_weights(config, checkpoint["weights"])
    except (TypeError, RecursionError) as error:
        raise ValueError("invalid checkpoint structure") from error


def save_checkpoint(path, config, weights):
    path = Path(path)
    encoded = json.dumps(
        {"version": 1, "config": config.to_dict(), "weights": validate_weights(config, weights)},
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(encoded) > _MAX_BYTES:
        raise ValueError("checkpoint exceeds 8 MiB")
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(encoded)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
