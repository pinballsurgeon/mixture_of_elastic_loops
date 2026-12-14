# architecture and integration contract

input rows have shape [batch, tokens x features] in token order. the default tokens contain four state features, four more state features, and four context features. the caller owns feature ordering and preprocessing. values must be finite and in [-1e6, 1e6]. an optional [batch, tokens] boolean mask marks visible tokens with `True`. each example needs at least one visible token. the mask removes hidden tokens from attention keys and zeros their flat features and projected residuals before the loop bank. hidden attention query rows are zero in traces.

a learned embedding and position table feed pre-normalized self-attention. a residual and a pre-normalized `GELU` feed-forward block produce encoded tokens. a shared per-token projection adds back to the original input. an encoder initializes identical loop states. the input-conditioned router is row-normalized over senders and includes self-links. all branches read the same previous-round snapshot, exchange weighted messages, and write their own residual mlp updates. the router is shared across rounds. a positive uniform prior is mixed into the output gates at the default settings. the shared linear head reads the gated mixture.

for encoded input `x` and `n` loops, the row index of `routing` identifies the receiving loop. the column index identifies the sender.

```text
routing = softmax(route(x).reshape(n, n), axis=sender)
gates = (1 - gate_prior) * softmax(gate(x)) + gate_prior / n
h[i, 0] = tanh(enc(x))
z[i, t] = h[i, t] + message_scale * sum_j(routing[i, j] * h[j, t])
h[i, t+1] = h[i, t] + update_scale * down_i(tanh(up_i(z[i, t])))
prediction = out(sum_i(gates[i] * h[i, rounds]))
```

the default uses width 12, two heads, a width-24 feed-forward block, loop mlp widths 8/16/32, three rounds, message scale 0.35, update scale 0.4, and a gate prior of 0.05. `ModelConfig` validates these dimensions and limits the total to 250,000 parameters. normalization is `LayerNorm`, positions are learned, activation and residual rules are fixed, and dropout is zero in this first schema.

| `ModelConfig` field | default | range | controls |
|---|---:|---|---|
| `tokens` | 3 | 1–32 | number of input tokens |
| `features` | 4 | 1–256 | scalars per token |
| `width` | 12 | 1–256, divisible by `heads` | attention embedding width |
| `heads` | 2 | 1–256, divisor of `width` | equal-width attention heads |
| `feedforward` | 24 | 1–256 | transformer feed-forward hidden width |
| `loop_widths` | (8, 16, 32) | 1–8 widths of 1–256 each | branches and mlp hidden widths |
| `rounds` | 3 | 1–32 | synchronized loop updates |
| `outputs` | 8 | 1–256 | output dimension |
| `message_scale` | 0.35 | [0, 1] | scale on routed messages before the branch mlp |
| `update_scale` | 0.4 | [0, 1] | scale on loop residual updates |
| `gate_prior` | 0.05 | [0, 1] | uniform share of the gate mixture |
| `norm_epsilon` | 1e-5 | [1e-12, 1] | `LayerNorm` variance offset |

use `config.inputs` for the flat input width, `config.parameter_shapes()` for parameter names and shapes, and `model.named_parameters()` for trainable pytorch tensors. the checkpoint records every configuration field, including defaults.

elasticity comes from changes in attention, messages, gates, and output contributions. every loop executes every configured round. the shared linear head supplies the output bias once.

## fitting

the pytorch convenience method `fit(inputs, targets, mask=None)` accepts targets of shape [batch, outputs]. it defaults to one epoch, batch size 128, shuffled batches, mean squared error, and a new adam optimizer with pytorch's defaults. pass an optimizer to control learning rates or retain optimizer state across calls. pass a scalar batch-mean loss function for other objectives and an optional device-matched generator for repeatable shuffling. the method returns one sample-weighted loss per epoch and restores the previous training mode. for data loaders, schedulers, mixed precision, or streaming training, use the standard pytorch forward and optimizer apis.

## tracing

`trace(batch, examples=[0])` returns dictionaries in the requested example order, with at most eight examples and 200,000 values per call. axes below omit the example axis. the reference backend returns nested python lists and the torch backend detaches traces to cpu lists.

| field | axes |
|---|---|
| prediction | output |
| attention | head, query token, key token |
| gates | loop |
| routing | receiver loop, sender loop |
| loop_states | round after update, loop, state feature |
| contributions | loop, output |

summing the contributions and adding the output bias reconstructs the prediction within floating-point tolerance. the film normalizes each contribution vector's euclidean norm by the sum of the norms. attention and contribution values describe a forward pass. causal attribution requires interventions.

## checkpoints

version 1 is one utf-8 json file containing version, config, and weights. each weight key holds a row-major flat list. parameter shapes are derived from `ModelConfig`. readers check names, lengths, finite numeric values, and an 8 mib size limit. writes replace the target atomically after validation. checkpoints contain model weights only. the training example writes a separate run manifest. loading uses local json and needs no python object deserialization.

the two backends share the schema. torch defaults to float32 and accepts an explicit dtype on load. standard-library arithmetic uses python float. small numeric differences are expected.
