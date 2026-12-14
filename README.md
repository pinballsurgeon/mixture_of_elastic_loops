# Mixture of Elastic Loops

MoEL is a research prototype for combining Transformer attention with recurrent, communicating MLP loops. The default model has 3,284 parameters. It takes 12 scalar features arranged as three tokens and predicts eight values. The included checkpoint was trained on a synthetic ordered-composition task.

## Install and predict

From this repository, with Python 3.11 or newer:

```sh
python -m pip install .
python examples/predict.py
python examples/predict.py --trace
```

The reference backend has zero runtime dependencies. A source build uses setuptools. The example checkpoint ships with the repository and runs locally.

```python
from moel import ElasticLoopModel

model = ElasticLoopModel.from_checkpoint("examples/ordered-model.json")
batch = [[0.1] * 12]
predictions = model.predict(batch)
trace = model.trace(batch, examples=[0])
```

## Train and integrate

```sh
python -m pip install ".[torch]"
python examples/train_synthetic.py smoke.checkpoint.json
python examples/predict.py smoke.checkpoint.json
```

To reproduce the included checkpoint's training protocol, pass `--epochs-per-phase 100 --updates-per-epoch 16` to the trainer. The default invocation is a short integration run.

```python
import torch
from moel import ModelConfig
from moel.torch_backend import ElasticLoopModel

model = ElasticLoopModel(ModelConfig())
inputs = torch.randn(64, model.config.inputs)
targets = (inputs[:, :8] + inputs[:, 8:].mean(dim=1, keepdim=True)).tanh()
loss_history = model.fit(inputs, targets, epochs=10, batch_size=16)
predictions = model.predict(inputs)
model.save_checkpoint("model.checkpoint.json")
```

The torch backend is an ordinary `torch.nn.Module`. Call `model(inputs)` in a custom training loop, or use `fit` for in-memory regression data. Move the model to the desired device and use input and target tensors with the same device and dtype. Its `predict` and `trace` methods disable gradient recording. The reference implementation uses Python sequences and is intended for small models, inspection, and portable integration.

- [Architecture, API, checkpoint and trace schema](docs/architecture.md)
- [Prototype audit and evidence](docs/evidence.md)
- [Model card](docs/model-card.md)
- [Apache License 2.0](LICENSE)
