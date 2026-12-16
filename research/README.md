# research record

this technical report studies the transformer-backed vector model released in `moel` 0.1.0. it covers arithmetic, memory, cpu latency, training, and fixed-checkpoint interventions. the source revision underlying the analysis is `bd4ff5f31f5a205949be39f1b9d246cab77e4fab`. the checkpoint and its training manifest are in the parent repository's `examples` directory.

the [elastic scheduling follow-up](elastic-schedule.md) covers task-conditioned widths, rounds, connectivity, and optimizer rates. it includes a fine-tuned checkpoint and a runnable demo.

the original report and artifact archive are available in the [zenodo record](https://doi.org/10.5281/zenodo.25202892). the elastic scheduling follow-up is documented here.

| artifact | contents |
|---|---|
| [paper.pdf](paper.pdf) and [paper.md](paper.md) | technical report and source |
| [figures](figures/) | loss curves, paired deviations, latency, and activation-save volume, in png and pdf |
| [study.json](results/study.json) | timing samples, environment, modeled counts, memory metrics, and fixed-checkpoint interventions |
| [inference.csv](results/inference.csv), [autograd.csv](results/autograd.csv), [quality.csv](results/quality.csv) | plots and tables in tabular form |
| [paired-training.json](results/paired-training.json) | all 20 paired runs, per-epoch validation trajectories, and held-out metrics |
| [energy protocol](energy-protocol.md) | measurement boundary, sampling, and analysis procedure |
| [deposit metadata](deposit.json) | draft record title, description, and relationships |
| [archive scope](archive-scope.md) | proposed record boundaries and submission checks |

## reproduction

from the repository root:

```sh
python -m pip install ".[torch]"
python -m research.measure
python -m research.paired_training
python -m pip install matplotlib mistune
python -m research.figures
python -m research.render_paper paper.html
```

pytorch is used for the measured backend and learning experiments. matplotlib and mistune are artifact tools. they are outside the core and training installs. print the rendered html as a4 pdf with a chromium browser, with headers and footers disabled. the render script uses local equations and images.

latency depends on hardware and runtime. the benchmark records one host with one torch thread. the paired training screen is update-matched with five teachers. the complete release training command is in the repository readme. no energy readings are included.
