# mixture of elastic loops

`moel` is a small transformer-backed regression model with recurrent, communicating mlp branches. the reference backend runs on standard python. the optional pytorch backend trains the same model and exports checkpoints both backends can read.

[publication and artifacts on zenodo](https://doi.org/10.5281/zenodo.25202892)

## architecture

```mermaid
flowchart LR
    X["input tokens"] --> A["self-attention + feed-forward"]
    A --> E["encoded input"]
    E --> S["initial loop states"]
    E --> R["router"]
    E --> G["output gates"]
    R --> L["three rounds of message exchange and loop updates"]
    S --> L
    L --> M["weighted sum"]
    G --> M
    M --> O["shared linear readout"]
```

the default model takes 12 scalars as three tokens and predicts eight values. it has two attention heads, three loops with hidden widths of 8, 16 and 32, and 3,284 trainable parameters. routing and gate weights depend on the input. each loop runs all three rounds.

| epoch 291 · two context signals | epoch 500 · four signals and scaling |
| --- | --- |
| ![training visualization at epoch 291](docs/images/epoch-291.png) | ![training visualization at epoch 500](docs/images/epoch-500.png) |

frames from the white-background research film. each loop's displayed share is the norm of its gated contribution to the shared readout, divided by the sum of the three norms. the figure shows the historical run. the included checkpoint comes from the separate run described below.

## install and predict

from the repository root, with python 3.11 or newer:

```sh
python -m pip install .
python examples/predict.py
python examples/predict.py --trace
```

```python
from moel import ElasticLoopModel

model = ElasticLoopModel.from_checkpoint("examples/ordered-model.json")
batch = [[0.1] * model.config.inputs]
predictions = model.predict(batch)
trace = model.trace(batch, examples=[0])
```

the checkpoint is included in the source repository. inference uses local files and has zero runtime dependencies. a source build uses setuptools.

## fit and export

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
inputs = torch.randn(64, model.config.inputs)
targets = (inputs[:, :8] + inputs[:, 8:].mean(dim=1, keepdim=True)).tanh()

losses = model.fit(inputs, targets, epochs=10, batch_size=16)
predictions = model.predict(inputs)
model.save_checkpoint("model.checkpoint.json")
```

use `model(inputs)` in a standard pytorch training loop. inputs and targets match the model's dtype and device. use `named_parameters()` to build optimizer groups and the checkpoint to transfer trained weights to the reference backend.

## full training run

```sh
python examples/train_synthetic.py ordered.checkpoint.json \
  --config examples/ordered-config.json \
  --seed 42107 --epochs-per-phase 100 --updates-per-epoch 16 --batch-size 128 \
  --learning-rates 0.00075 0.000375 0.000375 0.00075 \
  --betas 0.9 0.999 --adam-eps 1e-8 --weight-decay 0
```

this runs five curriculum phases for 8,000 updates. the trainer selects a checkpoint by validation nmse in the last phase and writes a json manifest with the resolved settings and held-out scores. the included run scored **0.08434** on standard inputs and **0.12030** at 1.5× state scale. both scores come from one synthetic teacher and seed. [run manifest](examples/ordered-model.json.manifest.json)

## elastic execution experiment

the experimental executor uses a task cue to select each loop's active width, round count, and incoming links. it slices the stored weights and skips unused updates. the three schedules cost 4,608, 6,096, and 8,736 counted multiply–accumulates per example.

```sh
python -m pip install -e ".[torch]"
python -m research.elastic_demo
```

on three paired synthetic teachers, the elastic schedule reached mean test nmse of 0.35935 against 0.43265 for the fixed schedule at nearly the same counted compute. mixed batches ran slower on the measured cpu. the experiment uses supplied schedules and an explicit cue. [results and reproduction](research/elastic-schedule.md)

## reference

- [model configuration, ranges, masks, and checkpoint format](docs/architecture.md)
- [training arguments, ranges, and curriculum](docs/training.md)
- [checkpoint model card](docs/model-card.md)
- [historical run and parity checks](docs/evidence.md)
- [research report and reproducibility artifacts](research/README.md)
- [apache-2.0 license](LICENSE)

## citation

Ehlers, Dan (2026). *MoEL Mixture of Elastic Loops*. Zenodo. [10.5281/zenodo.25202892](https://doi.org/10.5281/zenodo.25202892)
