# training reference

the ordered synthetic trainer takes 12 flat inputs and predicts eight values. you can change token grouping as long as the product of tokens and features is 12. the general pytorch api supports other shapes through `ModelConfig`.

| argument | default | accepted values |
| --- | --- | --- |
| checkpoint path | required | writable file path with an existing parent directory |
| `--config` | built-in model defaults | path to a json object containing model fields |
| `--seed` | 42107 | integer from 0 through `(2**63 - 572) // 83` |
| `--epochs-per-phase` | 2 | positive integer |
| `--updates-per-epoch` | 8 | positive integer |
| `--batch-size` | 128 | positive integer |
| `--learning-rates` | 0.00075 for the first loop and shared group, 0.000375 for each other loop | one positive finite number per loop, then one for shared parameters |
| `--betas` | 0.9 0.999 | two numbers in [0, 1) |
| `--adam-eps` | 1e-8 | positive finite number |
| `--weight-decay` | 0 | nonnegative finite number |

five phases expose zero through four context signals. the first four use state scale 1.0. the final phase draws a scale per example uniformly from 0.7 to 1.3. each optimizer update draws a fresh batch. training runs on one cpu thread with adam and mean squared error.

validation uses 1,024 examples with all context signals visible. the two test splits contain 4,096 examples each. they use state scales of 1.0 and 1.5 and separate random streams. test scoring happens after final-phase checkpoint selection. normalized mean squared error is the mean squared prediction error divided by the mean squared target.

for a custom training loop, use the pytorch backend directly with your own optimizer, loss, batching, and validation policy. the `fit` method covers in-memory batches and exposes epochs, batch size, an optimizer, a scalar batch-mean loss, masking, and optional shuffling with an explicit generator.
