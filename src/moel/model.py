import math
from itertools import islice

from .checkpoint import load_checkpoint, validate_weights


def _dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def _softmax(values):
    peak = max(values)
    weights = [math.exp(value - peak) for value in values]
    total = sum(weights)
    return [weight / total for weight in weights]


def _gelu(value):
    return value * 0.5 * (1 + math.erf(value / math.sqrt(2)))


def _indices(examples, size, config):
    indices = tuple(islice(examples, 9))
    if len(indices) > 8 or any(type(i) is not int or not 0 <= i < size for i in indices):
        raise ValueError("trace requires up to eight valid example indices")
    loops = len(config.loop_widths)
    elements = (
        config.heads * config.tokens**2 + loops + loops**2
        + config.rounds * loops * config.inputs + (loops + 1) * config.outputs
    )
    if elements * len(indices) > 200_000:
        raise ValueError("trace exceeds 200,000 values; request fewer examples")
    return indices


class ElasticLoopModel:
    """Standard-library inference for a configured MoEL checkpoint."""

    def __init__(self, config, weights):
        self.config = config
        self._weights = validate_weights(config, weights)

    @classmethod
    def from_checkpoint(cls, path):
        return cls(*load_checkpoint(path))

    def predict(self, batch, *, mask=None):
        rows, masks = self._validate(batch, mask)
        return [self._forward(row, keep, False) for row, keep in zip(rows, masks)]

    def trace(self, batch, *, mask=None, examples=(0,)):
        rows, masks = self._validate(batch, mask)
        return [self._forward(rows[i], masks[i], True) for i in _indices(examples, len(rows), self.config)]

    def _validate(self, batch, mask):
        config = self.config
        if not isinstance(batch, (list, tuple)) or not batch:
            raise ValueError("batch must be a nonempty sequence of input rows")
        for row in batch:
            if not isinstance(row, (list, tuple)) or len(row) != config.inputs:
                raise ValueError(f"each input row must contain {config.inputs} features")
            if any(type(value) not in (int, float) or not -1e6 <= value <= 1e6 for value in row):
                raise ValueError("inputs must be finite numbers in [-1e6, 1e6]")
        if mask is None:
            return batch, [(True,) * config.tokens] * len(batch)
        if not isinstance(mask, (list, tuple)) or len(mask) != len(batch):
            raise ValueError("mask must have one row per example")
        for row in mask:
            if (not isinstance(row, (list, tuple)) or len(row) != config.tokens
                    or any(type(value) is not bool for value in row) or not any(row)):
                raise ValueError("mask rows require one boolean per token and at least one True")
        return batch, mask

    def _linear(self, name, vector):
        weight = self._weights[f"{name}.weight"]
        bias = self._weights[f"{name}.bias"]
        stride = len(vector)
        return [_dot(vector, weight[i * stride:(i + 1) * stride]) + b for i, b in enumerate(bias)]

    def _norm(self, name, vector):
        average = sum(vector) / len(vector)
        centered = [value - average for value in vector]
        scale = math.sqrt(_dot(centered, centered) / len(vector) + self.config.norm_epsilon)
        return [
            value / scale * weight + bias
            for value, weight, bias in zip(centered, self._weights[f"{name}.weight"], self._weights[f"{name}.bias"])
        ]

    def _attention(self, tokens, keep, trace):
        config = self.config
        width = config.width
        head_width = width // config.heads
        packed_weight = self._weights["att.in_proj_weight"]
        packed_bias = self._weights["att.in_proj_bias"]
        projections = []
        for token in tokens:
            normalized = self._norm("norm1", token)
            projections.append([
                _dot(normalized, packed_weight[i * width:(i + 1) * width]) + bias
                for i, bias in enumerate(packed_bias)
            ])
        attended = [[] for _ in tokens]
        maps = []
        allowed = [index for index, visible in enumerate(keep) if visible]
        for head in range(config.heads):
            start = head * head_width
            stop = start + head_width
            queries = [row[start:stop] for row in projections]
            keys = [row[width + start:width + stop] for row in projections]
            values = [row[2 * width + start:2 * width + stop] for row in projections]
            head_map = []
            for index, query in enumerate(queries):
                weights = [0.0] * len(tokens)
                if keep[index]:
                    match = _softmax([_dot(query, keys[j]) / math.sqrt(head_width) for j in allowed])
                    for j, weight in zip(allowed, match):
                        weights[j] = weight
                attended[index].extend(_dot(weights, column) for column in zip(*values))
                if trace:
                    head_map.append(weights)
            if trace:
                maps.append(head_map)
        return [self._linear("att.out_proj", row) for row in attended], maps

    def _encode(self, vector, keep, trace):
        config = self.config
        features = config.features
        position = self._weights["pos"]
        state = []
        tokens = []
        for i, visible in enumerate(keep):
            row = vector[i * features:(i + 1) * features] if visible else [0.0] * features
            embedding = self._linear("embed", row)
            state.extend(row)
            tokens.append([value + position[i * config.width + j] for j, value in enumerate(embedding)])
        attended, maps = self._attention(tokens, keep, trace)
        for i, visible in enumerate(keep):
            if visible:
                residual = [a + b for a, b in zip(tokens[i], attended[i])]
                hidden = [_gelu(value) for value in self._linear("ff.0", self._norm("norm2", residual))]
                updated = [a + b for a, b in zip(residual, self._linear("ff.2", hidden))]
                for j, value in enumerate(self._linear("read", updated)):
                    state[i * features + j] += value
        return state, maps

    def _forward(self, vector, keep, trace):
        config = self.config
        count = len(config.loop_widths)
        encoded, attention = self._encode(vector, keep, trace)
        seed = [math.tanh(value) for value in self._linear("enc", encoded)]
        states = [seed] * count
        routing = self._linear("route", encoded)
        routing = [_softmax(routing[i:i + count]) for i in range(0, len(routing), count)]
        gates = [(1 - config.gate_prior) * weight + config.gate_prior / count
                 for weight in _softmax(self._linear("gate", encoded))]
        rounds = []
        for _ in range(config.rounds):
            columns = list(zip(*states))
            next_states = []
            for i, state in enumerate(states):
                message = [_dot(routing[i], column) for column in columns]
                updated = [value + config.message_scale * msg for value, msg in zip(state, message)]
                hidden = [math.tanh(value) for value in self._linear(f"up.{i}", updated)]
                delta = self._linear(f"down.{i}", hidden)
                next_states.append([value + config.update_scale * change for value, change in zip(state, delta)])
            states = next_states
            if trace:
                rounds.append(states)
        mixed = [_dot(gates, column) for column in zip(*states)]
        prediction = self._linear("out", mixed)
        if not trace:
            return prediction
        bias = self._weights["out.bias"]
        contributions = [
            [gate * (value - offset) for value, offset in zip(self._linear("out", state), bias)]
            for gate, state in zip(gates, states)
        ]
        return {"prediction": prediction, "attention": attention, "gates": gates, "routing": routing,
                "loop_states": rounds, "contributions": contributions}
