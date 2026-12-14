from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True, slots=True)
class ModelConfig:
    tokens: int = 3
    features: int = 4
    width: int = 12
    heads: int = 2
    feedforward: int = 24
    loop_widths: tuple[int, ...] = (8, 16, 32)
    rounds: int = 3
    outputs: int = 8
    message_scale: float = 0.35
    update_scale: float = 0.4
    gate_prior: float = 0.05
    norm_epsilon: float = 1e-5

    def __post_init__(self):
        for name in ("tokens", "features", "width", "heads", "feedforward", "rounds", "outputs"):
            value = getattr(self, name)
            limit = 32 if name in ("tokens", "rounds") else 256
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError(f"{name} must be an integer in [1, {limit}]")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        widths = self.loop_widths
        if not isinstance(widths, (list, tuple)) or not 1 <= len(widths) <= 8:
            raise ValueError("loop_widths must contain 1 to 8 widths")
        if any(type(width) is not int or not 1 <= width <= 256 for width in widths):
            raise ValueError("loop widths must be integers in [1, 256]")
        object.__setattr__(self, "loop_widths", tuple(widths))
        for name in ("message_scale", "update_scale", "gate_prior", "norm_epsilon"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a number in [0, 1]")
        if self.norm_epsilon < 1e-12:
            raise ValueError("norm_epsilon must be at least 1e-12")
        if self.parameter_count > 250_000:
            raise ValueError("configuration exceeds the 250,000 parameter limit")

    @property
    def inputs(self):
        return self.tokens * self.features

    @property
    def parameter_count(self):
        return sum(math.prod(shape) for shape in self.parameter_shapes().values())

    def parameter_shapes(self):
        width, inputs, loops = self.width, self.inputs, len(self.loop_widths)
        shapes = {
            "pos": (self.tokens, width),
            "att.in_proj_weight": (3 * width, width),
            "att.in_proj_bias": (3 * width,),
        }
        linear = {
            "embed": (self.features, width),
            "att.out_proj": (width, width),
            "ff.0": (width, self.feedforward),
            "ff.2": (self.feedforward, width),
            "read": (width, self.features),
            "enc": (inputs, inputs),
            "route": (inputs, loops * loops),
            "gate": (inputs, loops),
            "out": (inputs, self.outputs),
        }
        for index, size in enumerate(self.loop_widths):
            linear[f"up.{index}"] = (inputs, size)
            linear[f"down.{index}"] = (size, inputs)
        for name, (source, target) in linear.items():
            shapes[f"{name}.weight"] = (target, source)
            shapes[f"{name}.bias"] = (target,)
        for name in ("norm1", "norm2"):
            for field in ("weight", "bias"):
                shapes[f"{name}.{field}"] = (width,)
        return shapes

    def to_dict(self):
        return asdict(self)
