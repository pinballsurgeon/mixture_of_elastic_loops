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

model = ElasticLoopModel.from_checkpoint("examples/smoke-model.json")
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

```python
import torch
from moel import ModelConfig
from moel.torch_backend import ElasticLoopModel

model = ElasticLoopModel(ModelConfig())
prediction = model(torch.zeros(2, 12))
prediction.square().mean().backward()
model.save_checkpoint("model.checkpoint.json")
```

The torch backend is an ordinary `torch.nn.Module`. Move it to the desired device before training and use input tensors with the same device and dtype. Its `predict` and `trace` methods disable gradient recording. The reference implementation uses Python sequences and is intended for small models, inspection, and portable integration.

- [Architecture, API, checkpoint and trace schema](docs/architecture.md)
- [Prototype audit and evidence](docs/evidence.md)
- [Model card](docs/model-card.md)
- [Apache License 2.0](LICENSE)
