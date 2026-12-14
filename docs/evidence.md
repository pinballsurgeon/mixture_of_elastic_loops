# prototype audit and evidence

the first public architecture is the fixed-round transformer prototype used for the film. this choice preserves the behavior of the recorded graph while exposing configuration and a shared checkpoint. the package independently initializes trainable models and provides a split-isolated trainer. the legacy script used a single global rng for initialization and data and evaluated its last epoch. the package example uses independent rng streams and selects the best validation checkpoint in the final curriculum phase.

| workspace source | sha-256 |
|---|---|
| loop_film/train_transformer.py | fc9e844f41ea1e7b868cd3f6a78ef7c47f7493d92b765e1d9d5c4eb43c881b05 |
| loop_film/history_transformer.npz | c5f5820e94339159a8f8f0ef2abdcef7a71c4adabe3ea363df034f632d9bbed7 |
| loop_film/results_transformer.json | f4271e4d038c08ebd84bd82057aa3d53e20980306f16a97e8d991fb3c4a7e862 |

a local compatibility check loaded the saved weight history at epochs 0, 100, 200, 300, 400, and 500. maximum absolute deviation from the archived probe prediction was 2.20e-7 for the reference backend and 2.98e-7 for pytorch. recomputed contribution shares differed by at most 1.36e-7 from the film formula. this was a checkpoint replay, with no historical retraining. the public example checkpoint is a new run.

the package trainer completed 500 epochs and 8,000 updates on pytorch 2.15.0 cpu. its validation-selected checkpoint scored 0.08434 standard-scale test nmse and 0.12030 at 1.5x scale. it was exported and loaded by the reference backend. checkpoint sha-256 is `dd355079ca2e76fcee75b6bbaa42c460fed1802acc4a32150622e49efb8ff3b2`.

the legacy results record seed 42107, 500 epochs, 8,000 updates, and test nmse of about 0.03739 at standard scale and 0.06095 at 1.5x state scale. those results cover a single teacher and seed. the earlier mlp and wave 20 ensemble experiments use different protocols or mechanisms and do not isolate the effect of transformer attention or loop messaging.

before comparative claims, run matched transformer, mlp, recurrent, and moe controls plus fixed-gate and no-message ablations. match splits, budgets, seeds, and tuning methodology. record parameters, throughput, latency, memory, and accuracy. the historical source and history stay in the research workspace.
