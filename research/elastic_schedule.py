from dataclasses import dataclass
import math

import torch
from torch import nn

from moel.torch_backend import ElasticLoopModel


@dataclass(frozen=True)
class Schedule:
    widths: tuple[int, ...]
    rounds: tuple[int, ...]
    senders: tuple[tuple[int, ...], ...]

    def validate(self, config):
        count = len(config.loop_widths)
        if not len(self.widths) == len(self.rounds) == len(self.senders) == count:
            raise ValueError("schedule needs a width, round count, and sender list per loop")
        for width, maximum, rounds, senders in zip(self.widths, config.loop_widths, self.rounds, self.senders):
            if type(width) is not int or not 1 <= width <= maximum:
                raise ValueError("active width must be within its stored loop width")
            if type(rounds) is not int or not 0 <= rounds <= config.rounds:
                raise ValueError("invalid round count")
            if any(type(sender) is not int or not 0 <= sender < count for sender in senders):
                raise ValueError("invalid sender")
            if len(set(senders)) != len(senders) or (rounds == 0 and senders):
                raise ValueError("sender lists must be unique and inactive receivers have no senders")

    def macs(self, config):
        self.validate(config)
        t, f, d, q, s = config.tokens, config.features, config.width, config.feedforward, config.inputs
        count = len(self.widths)
        front = t * (2 * f * d + 4 * d**2 + 2 * d * q) + 2 * t**2 * d
        fixed = s * (s + 2 * count + config.outputs + sum(map(len, self.senders)))
        updates = s * sum(r * (2 * w + len(edges)) for w, r, edges in zip(self.widths, self.rounds, self.senders))
        return front + fixed + updates


SCHEDULES = (
    Schedule((2, 4, 8), (1, 1, 1), ((), (), ())),
    Schedule((4, 8, 16), (1, 2, 3), ((1,), (0, 2), (0, 1))),
    Schedule((8, 16, 32), (3, 3, 3), ((0, 1, 2),) * 3),
)


class ElasticScheduleModel(nn.Module):
    """Execute stored MLP prefixes and synchronous updates selected by a task cue."""

    def __init__(self, backbone: ElasticLoopModel, schedules=SCHEDULES, *, cue_index=-1, thresholds=(-0.4, 0.4)):
        super().__init__()
        if not callable(getattr(backbone, "_encode", None)):
            raise RuntimeError('the elastic demo needs moel from this checkout. run python -m pip install -e ".[torch]" from the repository root')
        self.backbone = backbone
        self.schedules = tuple(schedules)
        self.cue_index = cue_index
        self.thresholds = tuple(thresholds)
        if not -backbone.config.inputs <= cue_index < backbone.config.inputs:
            raise ValueError("cue index is outside the input")
        if (len(self.schedules) != len(self.thresholds) + 1
                or any(not math.isfinite(value) for value in self.thresholds)
                or any(not a < b for a, b in zip(self.thresholds, self.thresholds[1:]))):
            raise ValueError("one more schedule than ordered thresholds is required")
        for schedule in self.schedules:
            schedule.validate(backbone.config)

    def schedule_ids(self, batch):
        cue = batch[:, self.cue_index].contiguous()
        return torch.bucketize(cue, cue.new_tensor(self.thresholds))

    def forward(self, batch, *, forced_schedule=None):
        model = self.backbone
        model._validate(batch, None)
        if forced_schedule is not None and (
            type(forced_schedule) is not int or not 0 <= forced_schedule < len(self.schedules)
        ):
            raise ValueError("invalid forced schedule index")
        encoded, _ = model._encode(batch, None, False)
        if forced_schedule is not None:
            return self._execute(encoded, self.schedules[forced_schedule])
        if len(batch) == 1:
            return self._execute(encoded, self.schedules[self.schedule_ids(batch).item()])
        ids = self.schedule_ids(batch)
        output = batch.new_empty((len(batch), model.config.outputs))
        for index, schedule in enumerate(self.schedules):
            rows = (ids == index).nonzero(as_tuple=True)[0]
            if rows.numel():
                output = output.index_copy(0, rows, self._execute(encoded[rows], schedule))
        return output

    def _execute(self, encoded, schedule):
        model = self.backbone
        config = model.config
        count = len(schedule.widths)
        initial = model.enc(encoded).tanh()
        states = [initial] * count
        routing = []
        for i, senders in enumerate(schedule.senders):
            if senders:
                rows = [i * count + sender for sender in senders]
                logits = nn.functional.linear(encoded, model.route.weight[rows], model.route.bias[rows])
                routing.append(logits.softmax(dim=-1).unsqueeze(1))
            else:
                routing.append(None)
        gates = (1 - config.gate_prior) * model.gate(encoded).softmax(dim=-1) + config.gate_prior / count
        for step in range(max(schedule.rounds)):
            updated = states.copy()
            for i, (width, rounds, senders) in enumerate(zip(schedule.widths, schedule.rounds, schedule.senders)):
                if step >= rounds:
                    continue
                source = states[i]
                if senders:
                    sending_states = torch.stack([states[sender] for sender in senders], dim=1)
                    message = (routing[i] @ sending_states).squeeze(1)
                    source = source + config.message_scale * message
                up, down = model.up[i], model.down[i]
                hidden = nn.functional.linear(source, up.weight[:width], up.bias[:width]).tanh()
                delta = nn.functional.linear(hidden, down.weight[:, :width], down.bias)
                updated[i] = states[i] + config.update_scale * delta
            states = updated
        return model.out((gates.unsqueeze(-1) * torch.stack(states, dim=1)).sum(dim=1))
