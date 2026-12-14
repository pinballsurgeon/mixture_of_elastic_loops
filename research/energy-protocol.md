# energy measurement protocol

the archive contains timing, modeled arithmetic, and memory observations. it contains no physical energy measurements. elapsed time, nominal cpu power, and mac counts do not determine joules.

## measurement boundary

pick one boundary for each comparison: cpu package energy or system input energy from an external power meter. record the counter or meter, units, sampling cadence, CPU and memory, power plan, thread count, library version, ambient conditions, run order, benchmark source revision, and checkpoint hash. a package counter and a wall meter answer different questions. on linux, an available powercap domain exposes cumulative energy and a counter range. do not sum overlapping parent and child domains. account for wraparound and sample often enough to observe each wrap. [linux powercap documentation](https://docs.kernel.org/power/powercap/powercap.html)

## protocol

1. fix the batch size, precision, model, processor affinity, and input generation. exclude process setup and model loading from steady-state measurements, or report them as a separate mode.
2. warm up the exact workload. run long enough to exceed instrument resolution by a wide margin. use alternating or randomized condition order and repeat independent windows.
3. collect matched idle windows with the process resident and the same hardware settings. collect synchronized workload boundaries, elapsed time, power or counter readings, and completed examples or training updates.
4. report gross joules, elapsed time, idle power, idle-adjusted joules, joules per example or update, and intervals across replicate windows. retain negative adjusted values with an explanation when noise overwhelms the signal.
5. for a learning-efficiency comparison, report total energy to a predeclared validation target. report runs that never attain the target as censored and include the energy budget. evaluate the held-out test after checkpoint selection.

for meter samples at times t[i] with powers p[i], integrate via the trapezoid rule:

```text
gross_j = sum_i ((p[i] + p[i+1]) / 2) * (t[i+1] - t[i])
net_j = gross_j - mean_idle_w * active_seconds
j_per_example = net_j / completed_examples
```

record observations in separate active and idle csv files with columns `seconds,watts`. trim both series to their actual observation windows. for one paired window:

```sh
python -m research.energy active.csv idle.csv --examples 32768
```

the calculator integrates supplied samples. it cannot infer power from latency, measure physical energy, or correct sensor error. do not include machine-wide telemetry, personal host identifiers, or unrelated workloads in the deposit.
