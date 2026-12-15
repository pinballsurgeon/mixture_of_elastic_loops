try:
    import torch
    from torch import nn
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise ImportError("Install the optional backend with pip install 'moel[torch]'") from error

from .checkpoint import load_checkpoint, save_checkpoint
from .config import ModelConfig
from .model import _indices


class ElasticLoopModel(nn.Module):
    """Differentiable MoEL model with the shared checkpoint and trace schema."""

    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        width, inputs = config.width, config.inputs
        count = len(config.loop_widths)
        self.embed = nn.Linear(config.features, width)
        self.pos = nn.Parameter(torch.randn(config.tokens, width) * 0.2)
        self.norm1 = nn.LayerNorm(width, eps=config.norm_epsilon)
        self.att = nn.MultiheadAttention(width, config.heads, batch_first=True)
        self.norm2 = nn.LayerNorm(width, eps=config.norm_epsilon)
        self.ff = nn.Sequential(nn.Linear(width, config.feedforward), nn.GELU(), nn.Linear(config.feedforward, width))
        self.read = nn.Linear(width, config.features)
        self.enc = nn.Linear(inputs, inputs)
        self.route = nn.Linear(inputs, count * count)
        self.gate = nn.Linear(inputs, count)
        self.up = nn.ModuleList(nn.Linear(inputs, size) for size in config.loop_widths)
        self.down = nn.ModuleList(nn.Linear(size, inputs) for size in config.loop_widths)
        self.out = nn.Linear(inputs, config.outputs)

    @classmethod
    def from_checkpoint(cls, path, *, device=None, dtype=None):
        config, weights = load_checkpoint(path)
        model = cls(config).to(device=device, dtype=dtype)
        template = model.state_dict()
        model.load_state_dict({
            name: template[name].new_tensor(values).reshape(template[name].shape)
            for name, values in weights.items()
        })
        return model.eval()

    def save_checkpoint(self, path):
        weights = {name: tensor.detach().cpu().reshape(-1).tolist() for name, tensor in self.state_dict().items()}
        save_checkpoint(path, self.config, weights)

    def forward(self, batch, *, mask=None):
        self._validate(batch, mask)
        return self._forward(batch, mask, False)

    @torch.enable_grad()
    def fit(self, batch, targets, *, mask=None, epochs=1, batch_size=128,
            optimizer=None, loss_fn=None, shuffle=True, generator=None):
        """Fit on in-memory tensors and return one sample-weighted loss per epoch."""
        self._validate(batch, mask)
        if (not isinstance(targets, torch.Tensor) or targets.shape != (len(batch), self.config.outputs)
                or targets.device != batch.device or targets.dtype != batch.dtype
                or not bool(targets.isfinite().all())):
            raise ValueError("targets must be finite and match [batch, outputs], input dtype, and input device")
        for name, value in (("epochs", epochs), ("batch_size", batch_size)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        optimizer = torch.optim.Adam(self.parameters()) if optimizer is None else optimizer
        loss_fn = nn.functional.mse_loss if loss_fn is None else loss_fn
        history = []
        was_training = self.training
        self.train()
        try:
            for _ in range(epochs):
                indices = (torch.randperm(len(batch), device=batch.device, generator=generator)
                           if shuffle else torch.arange(len(batch), device=batch.device))
                total = 0.0
                for rows in indices.split(batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    prediction = self(batch[rows], mask=mask[rows] if mask is not None else None)
                    loss = loss_fn(prediction, targets[rows])
                    if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not bool(loss.isfinite()):
                        raise ValueError("loss_fn must return a finite scalar tensor")
                    loss.backward()
                    optimizer.step()
                    total += loss.detach().item() * len(rows)
                history.append(total / len(batch))
        finally:
            self.train(was_training)
        return history

    @torch.no_grad()
    def predict(self, batch, *, mask=None):
        return self(batch, mask=mask)

    @torch.no_grad()
    def trace(self, batch, *, mask=None, examples=(0,)):
        self._validate(batch, mask)
        indices = list(_indices(examples, len(batch), self.config))
        if not indices:
            return []
        prediction, fields = self._forward(batch[indices], mask[indices] if mask is not None else None, True)
        fields["prediction"] = prediction
        cpu = {key: value.cpu().tolist() for key, value in fields.items()}
        return [{key: value[i] for key, value in cpu.items()} for i in range(len(indices))]

    def _validate(self, batch, mask):
        config = self.config
        if not isinstance(batch, torch.Tensor) or batch.ndim != 2 or not len(batch) or batch.shape[1] != config.inputs:
            raise ValueError(f"batch must be a nonempty tensor of shape [batch, {config.inputs}]")
        if batch.dtype != self.pos.dtype or batch.device != self.pos.device:
            raise ValueError("batch dtype and device must match the model")
        if not bool((batch.abs() <= 1e6).all()):
            raise ValueError("inputs must be finite numbers in [-1e6, 1e6]")
        if mask is not None and (
            not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.device != batch.device
            or mask.shape != (len(batch), config.tokens) or not bool(mask.any(dim=1).all())
        ):
            raise ValueError("mask must be a boolean tensor on the input device with a visible token per example")

    def _encode(self, batch, mask, trace):
        config = self.config
        tokens = batch.reshape(-1, config.tokens, config.features)
        if mask is not None:
            tokens = tokens.masked_fill(~mask.unsqueeze(-1), 0)
        embedded = self.embed(tokens) + self.pos
        norm = self.norm1(embedded)
        attended, attention = self.att(
            norm, norm, norm, key_padding_mask=~mask if mask is not None else None,
            need_weights=trace, average_attn_weights=False,
        )
        residual = embedded + attended
        projected = self.read(residual + self.ff(self.norm2(residual)))
        if mask is not None:
            projected = projected.masked_fill(~mask.unsqueeze(-1), 0)
            if trace:
                attention = attention.masked_fill(~mask[:, None, :, None], 0)
        return (tokens + projected).flatten(1), attention

    def _forward(self, batch, mask, trace):
        config = self.config
        count = len(config.loop_widths)
        encoded, attention = self._encode(batch, mask, trace)
        states = self.enc(encoded).tanh().unsqueeze(1).expand(-1, count, -1)
        routing = self.route(encoded).reshape(-1, count, count).softmax(dim=-1)
        gates = (1 - config.gate_prior) * self.gate(encoded).softmax(dim=-1) + config.gate_prior / count
        rounds = []
        for _ in range(config.rounds):
            exchanged = states + config.message_scale * (routing @ states)
            deltas = [down(up(exchanged[:, i]).tanh()) for i, (up, down) in enumerate(zip(self.up, self.down))]
            states = states + config.update_scale * torch.stack(deltas, dim=1)
            if trace:
                rounds.append(states)
        prediction = self.out((gates.unsqueeze(-1) * states).sum(dim=1))
        if not trace:
            return prediction
        contributions = gates.unsqueeze(-1) * nn.functional.linear(states, self.out.weight)
        return prediction, {"attention": attention, "gates": gates, "routing": routing,
                            "loop_states": torch.stack(rounds, dim=1), "contributions": contributions}
