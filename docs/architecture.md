# Architecture and integration contract

Input rows have shape [batch, tokens x features] in token order. The default tokens contain four state features, four more state features, and four context features. The caller owns feature ordering and preprocessing. Values must be finite and in [-1e6, 1e6]. An optional [batch, tokens] Boolean mask marks visible tokens with True. Each example needs at least one visible token. The mask removes hidden tokens from attention keys and zeros their flat features and projected residuals before the loop bank. Hidden attention query rows are zero in traces.

A learned embedding and position table feed pre-normalized self-attention. A residual and a pre-normalized GELU feed-forward block produce encoded tokens. A shared per-token projection adds back to the original input. An encoder initializes identical loop states. The input-conditioned router is row-normalized over senders and includes self-links. All branches read the same previous-round snapshot, exchange weighted messages, and write their own residual MLP updates. The router is shared across rounds. A positive uniform prior is mixed into the output gates at the default settings. The shared linear head reads the gated mixture.

The default uses width 12, two heads, a width-24 feed-forward block, loop MLP widths 8/16/32, three rounds, message scale 0.35, update scale 0.4, and a gate prior of 0.05. ModelConfig validates these dimensions and limits the total to 250,000 parameters. Normalization is LayerNorm, positions are learned, activation and residual rules are fixed, and dropout is zero in this first schema.

| ModelConfig field | Default | Controls |
|---|---:|---|
| tokens | 3 | Number of input tokens |
| features | 4 | Scalars per token |
| width | 12 | Attention embedding width |
| heads | 2 | Equal-width attention heads |
| feedforward | 24 | Transformer feed-forward hidden width |
| loop_widths | (8, 16, 32) | Number of branches and each branch's MLP hidden width |
| rounds | 3 | Synchronized loop updates |
| outputs | 8 | Output dimension |
| message_scale | 0.35 | Scale on routed messages before the branch MLP |
| update_scale | 0.4 | Scale on loop residual updates |
| gate_prior | 0.05 | Uniform share of the gate mixture |
| norm_epsilon | 1e-5 | LayerNorm variance offset |

Use `config.inputs` for the flat input width, `config.parameter_shapes()` for parameter names and shapes, and `model.named_parameters()` for trainable PyTorch tensors. The checkpoint records every configuration field, including defaults.

Elasticity comes from changes in attention, messages, gates, and output contributions. Every loop executes every configured round. The shared linear head supplies the output bias once.

## Fitting

The PyTorch convenience method `fit(inputs, targets, mask=None)` accepts targets of shape [batch, outputs]. It defaults to one epoch, batch size 128, shuffled batches, mean squared error, and a new Adam optimizer with PyTorch's defaults. Pass an optimizer to control learning rates or retain optimizer state across calls. Pass a scalar batch-mean loss function for other objectives and an optional device-matched generator for repeatable shuffling. The method returns one sample-weighted loss per epoch and restores the previous training mode. For data loaders, schedulers, mixed precision, or streaming training, use the standard PyTorch forward and optimizer APIs.

## Tracing

`trace(batch, examples=[0])` returns dictionaries in the requested example order, with at most eight examples and 200,000 values per call. Axes below omit the example axis. The reference backend returns nested Python lists and the torch backend detaches traces to CPU lists.

| Field | Axes |
|---|---|
| prediction | output |
| attention | head, query token, key token |
| gates | loop |
| routing | receiver loop, sender loop |
| loop_states | round after update, loop, state feature |
| contributions | loop, output |

Summing the contributions and adding the output bias reconstructs the prediction within floating-point tolerance. The film normalizes each contribution vector's Euclidean norm by the sum of the norms. Attention and contribution values describe a forward pass. Causal attribution requires interventions.

## Checkpoints

Version 1 is one UTF-8 JSON file containing version, config, and weights. Each weight key holds a row-major flat list. Parameter shapes are derived from ModelConfig. Readers check names, lengths, finite numeric values, and an 8 MiB size limit. Writes replace the target atomically after validation. Checkpoints contain model weights only. The training example writes a separate run manifest. Loading uses local JSON and needs no Python object deserialization.

The two backends share the schema. Torch defaults to float32 and accepts an explicit dtype on load. Standard-library arithmetic uses Python float. Small numeric differences are expected.
