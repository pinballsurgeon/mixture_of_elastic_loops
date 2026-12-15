# task-conditioned elastic execution

this experiment starts from the published ordered-task checkpoint and fine-tunes it for a task with three declared levels of computation. the last context feature is a task cue. the executor maps it to a schedule using thresholds at -0.4 and 0.4. these thresholds and schedules are supplied by the experiment. the model learns the weights within the allowed computation.

| cue band | active mlp widths | rounds per loop | allowed incoming links | counted macs per example |
| --- | --- | --- | ---: | ---: |
| low | 2, 4, 8 | 1, 1, 1 | 0 | 4,608 |
| middle | 4, 8, 16 | 1, 2, 3 | 5 | 6,096 |
| high | 8, 16, 32 | 3, 3, 3 | 9 | 8,736 |

the executor slices the stored matrices before computing each mlp. it skips completed updates and gathers only the specified senders. the middle profile admits senders (1), (0, 2), and (0, 1) for receivers 0, 1, and 2 respectively. the high profile includes self-links and reproduces the released forward pass. all active receivers read the same previous-round state. a completed loop can still send its last state and contribute to the final prediction. the total stored parameter count stays at 3,284.

## fine-tuning protocol

the low-tier target is 0.25 times the input state. the high-tier target is the ordered nonlinear teacher used in the release, evaluated with the cue present. the middle tier averages these two targets. the cue centers at -0.8, 0, or 0.8 plus uniform jitter in [-0.1, 0.1]. this makes the difficulty label available to the executor.

all conditions start from the same released checkpoint and use the same training, validation, and test examples within each seed. there are three teacher seeds, 42107 through 42109. the released checkpoint was pretrained on teacher 42107. the other two teachers test fine-tuning from those weights onto new operators. each condition gets 300 adam updates on fresh batches of 128. checkpoint selection uses a separate 1,024-example validation set. the selected checkpoint is evaluated on 4,096 examples per seed.

| condition | mean held-out nmse | mean macs per example | cpu median ms per batch of 128, averaged across seeds |
| --- | ---: | ---: | ---: |
| elastic | 0.35935 | 6,459 | 4.19 |
| fixed full | 0.40854 | 8,736 | 2.69 |
| fixed small | 0.44579 | 4,608 | 1.12 |
| fixed near-mac control | 0.43265 | 6,432 | 2.84 |
| elastic with equal rates | 0.38733 | 6,459 | 4.52 |

the elastic schedule lowered mean nmse by about 17% relative to the fixed near-mac control and beat it on all three paired teachers. the fixed control uses widths 4, 8, and 12, three rounds per loop, and all nine links. the elastic version had lower error on two of three teachers against the full schedule with 26% fewer counted macs on average. its batch grouping and smaller operations made it slower here. these are forward counts and one-host timings on the prototype executor. they do not measure training compute, peak memory, or energy. the near-mac control is one fixed schedule and the elastic interventions change several mechanisms at once.

## task-conditioned learning rates

a separate 150-update study used single-tier training batches. both conditions used the same three teacher seeds, schedule, and base rates. one held the per-loop rates fixed. the other scaled each loop's rate by 0.5 plus half the ratio of that tier's width-times-rounds to the loop's mean across tiers. the shared group kept its base rate. the three scalings average to one for each loop across equally weighted tiers.

the task-scaled rates produced 0.58050 mean test nmse, compared with 0.58233 for fixed per-loop rates. the difference was small. this shows that the optimizer can vary rates with the task, while leaving open whether rate adaptation is worth using. neither the policy nor the rates were meta-learned.

## reproduction

from the repository root, install this checkout in editable mode so the demo picks up the local encoder. if you already installed the earlier release, this replaces that installation in the current python environment.

```sh
python -m pip install -e ".[torch]"
python -m research.elastic_experiment --export research/results/elastic-model.json
python -m research.elastic_experiment --mac-control --output research/results/elastic-schedule-mac-control.json
python -m research.elastic_experiment --lr-study --updates 150 --output research/results/elastic-schedule-lr.json
python -m research.elastic_demo
python -m unittest research.test_elastic_schedule -v
```

the demo holds the first 11 input features constant and changes the last feature. it prints each resulting prediction along with the active widths, update counts, senders, and counted macs. the supplied fine-tuned checkpoint contains the compatible backbone tensors. use the experimental executor to apply the schedules.

you can set the schedule in code. this example uses two profiles and selects between them at cue value zero:

```python
from moel.torch_backend import ElasticLoopModel
from research.elastic_schedule import ElasticScheduleModel, SCHEDULES, Schedule

backbone = ElasticLoopModel.from_checkpoint("research/results/elastic-model.json")
small = Schedule(widths=(2, 4, 8), rounds=(1, 1, 1), senders=((), (), ()))
model = ElasticScheduleModel(backbone, (small, SCHEDULES[-1]), cue_index=-1, thresholds=(0.0,))
```

changing the execution policy after fine-tuning can change accuracy. pass the intended schedules to the executor before adapting the checkpoint to a new task.

[main results](results/elastic-schedule.json) ? [near-mac control](results/elastic-schedule-mac-control.json) ? [learning-rate study](results/elastic-schedule-lr.json)

## next experiment

keep the known-cue schedule as a reference. then remove the explicit difficulty cue and train a policy to choose width, recurrence, and links from observed features. give the policy a declared compute penalty and compare it against a cue-based schedule, a shuffled policy, and fixed schedules matched on average compute. tune on training and validation teachers, freeze the budget penalty, and test on unseen teachers. sweep width, recurrence, and connectivity separately before attributing the gain to any one of them. measure latency and allocator memory independently of arithmetic, then repeat with a grouped execution path if the prototype overhead dominates.
