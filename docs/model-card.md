# Smoke checkpoint model card

The included model runs a small synthetic ordered-operator regression task. It exists to demonstrate loading, prediction, and trace inspection. Its exact training configuration, seed, validation history, and test NMSE are in [the run manifest](../examples/smoke-model.json.manifest.json).

Eight input features represent a synthetic state and four represent context. Two seeded transformations run in both orders. A context-dependent blend, plus a small base linear term, defines the target. Training exposes zero to four context features in stages. The final stage varies state scale from 0.7 to 1.3. Validation and both tests have independent RNG streams. The test splits share the same synthetic teacher.

This checkpoint is a short smoke run and has no external dataset. It has not been evaluated on language, real-world sensor data, or safety-critical decisions. Treat its metrics as a record of one integration run. It is unsuitable for downstream use beyond experiments with its input schema without retraining and evaluation.
