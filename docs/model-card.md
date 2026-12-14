# Ordered-composition checkpoint model card

The included model runs a small synthetic ordered-operator regression task. It was trained for 8,000 updates and demonstrates loading, prediction, and trace inspection. Its training configuration, seed, validation history, and test NMSE are in [the run manifest](../examples/ordered-model.json.manifest.json).

Eight input features represent a synthetic state and four represent context. Two seeded transformations run in both orders. A context-dependent blend, plus a small base linear term, defines the target. Training exposes zero to four context features in stages. The final stage varies state scale from 0.7 to 1.3. Validation and both tests have independent RNG streams. The test splits share the same synthetic teacher.

Training uses only the synthetic teacher. Treat its metrics as a record of one seed and one task family. Use the checkpoint for experiments with this task and input schema. Other datasets and applications require retraining and evaluation.
