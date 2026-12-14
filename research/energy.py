import argparse
import csv
import json
import math
from pathlib import Path


def integrate(path):
    with path.open(encoding="utf-8", newline="") as stream:
        points = [(float(row["seconds"]), float(row["watts"])) for row in csv.DictReader(stream)]
    if len(points) < 2 or any(not math.isfinite(t) or not math.isfinite(p) or p < 0 for t, p in points):
        raise ValueError("need at least two finite timestamps and nonnegative powers")
    joules = 0.0
    for (t1, p1), (t2, p2) in zip(points, points[1:]):
        if t2 <= t1:
            raise ValueError("timestamps must be strictly increasing")
        joules += (t2 - t1) * (p1 + p2) / 2
    return points[-1][0] - points[0][0], joules


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("active", type=Path)
    parser.add_argument("idle", type=Path)
    parser.add_argument("--examples", type=int, required=True)
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("examples must be positive")
    elapsed, gross = integrate(args.active)
    idle_elapsed, idle_gross = integrate(args.idle)
    idle_power = idle_gross / idle_elapsed
    net = gross - elapsed * idle_power
    print(json.dumps({
        "active_seconds": elapsed, "idle_seconds": idle_elapsed, "idle_watts": idle_power,
        "examples": args.examples, "gross_joules": gross, "net_joules": net,
        "gross_joules_per_example": gross / args.examples,
        "net_joules_per_example": net / args.examples,
    }, indent=2))


if __name__ == "__main__":
    main()
