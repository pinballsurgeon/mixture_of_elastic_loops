# Prototype audit and evidence

The first public architecture is the fixed-round Transformer prototype used for the film. This choice preserves the behavior of the recorded graph while exposing configuration and a shared checkpoint. The package independently initializes trainable models and provides a split-isolated trainer. The legacy script used a single global RNG for initialization and data and evaluated its last epoch. The package example uses independent RNG streams and selects the best validation checkpoint in the final curriculum phase.

| Workspace source | SHA-256 |
|---|---|
| loop_film/train_transformer.py | fc9e844f41ea1e7b868cd3f6a78ef7c47f7493d92b765e1d9d5c4eb43c881b05 |
| loop_film/history_transformer.npz | c5f5820e94339159a8f8f0ef2abdcef7a71c4adabe3ea363df034f632d9bbed7 |
| loop_film/results_transformer.json | f4271e4d038c08ebd84bd82057aa3d53e20980306f16a97e8d991fb3c4a7e862 |

A local compatibility check loaded the saved weight history at epochs 0, 100, 200, 300, 400, and 500. Maximum absolute deviation from the archived probe prediction was 2.20e-7 for the reference backend and 2.98e-7 for PyTorch. Recomputed contribution shares differed by at most 1.36e-7 from the film formula. This was a checkpoint replay, with no historical retraining. The public example checkpoint is a new run.

The package trainer completed 500 epochs and 8,000 updates on PyTorch 2.15.0 CPU. Its validation-selected checkpoint scored 0.08434 standard-scale test NMSE and 0.12030 at 1.5x scale. It was exported and loaded by the reference backend. Checkpoint SHA-256 is `dd355079ca2e76fcee75b6bbaa42c460fed1802acc4a32150622e49efb8ff3b2`.

The legacy results record seed 42107, 500 epochs, 8,000 updates, and test NMSE of about 0.03739 at standard scale and 0.06095 at 1.5x state scale. Those results cover a single teacher and seed. The earlier MLP and Wave 20 ensemble experiments use different protocols or mechanisms and do not isolate the effect of Transformer attention or loop messaging.

Before comparative claims, run matched Transformer, MLP, recurrent, and MoE controls plus fixed-gate and no-message ablations. Match splits, budgets, seeds, and tuning methodology. Record parameters, throughput, latency, memory, and accuracy. The historical source and history stay in the research workspace.
