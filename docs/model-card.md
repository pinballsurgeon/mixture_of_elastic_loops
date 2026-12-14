# ordered-composition checkpoint model card

the included model runs a small synthetic ordered-operator regression task. it was trained for 8,000 updates and demonstrates loading, prediction, and trace inspection. its training configuration, seed, validation history, and test nmse are in [the run manifest](../examples/ordered-model.json.manifest.json).

eight input features represent a synthetic state and four represent context. two seeded transformations run in both orders. a context-dependent blend, plus a small base linear term, defines the target. training exposes zero to four context features in stages. the final stage varies state scale from 0.7 to 1.3. validation and both tests have independent rng streams. the test splits share the same synthetic teacher.

training uses only the synthetic teacher. treat its metrics as a record of one seed and one task family. use the checkpoint for experiments with this task and input schema. other datasets and applications require retraining and evaluation.
