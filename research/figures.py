import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
COLORS = ["#087971", "#b45b30", "#5e5597", "#3b729b", "#6a6d70"]


def save(fig, name):
    for suffix in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"{name}.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def style(ax, title, xlabel, ylabel):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.23)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold"})
    benchmark = json.loads((ROOT / "results/study.json").read_text())
    manifest = json.loads((ROOT.parent / "examples/ordered-model.json.manifest.json").read_text())
    paired = json.loads((ROOT / "results/paired-training.json").read_text())["runs"]
    (ROOT / "figures").mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.4), layout="constrained")
    for backend, color in zip(("python", "torch_cpu"), COLORS):
        for batch, linestyle in ((1, "--"), (32, "-")):
            rows = [row for row in benchmark["inference"] if row["backend"] == backend and row["batch"] == batch]
            name = "pytorch" if backend == "torch_cpu" else "python"
            axes[0].plot([r["macs"] for r in rows], [r["median_ms"] for r in rows], marker="o",
                         color=color, linestyle=linestyle, label=f"{name}, batch {batch}")
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False)
    style(axes[0], "forward latency", "macs per example", "median ms per batch")
    rows = benchmark["autograd"]
    axes[1].bar([row["rounds"] for row in rows],
                [row["saved_tensor_payload_sum_bytes"] / 1024 for row in rows], color=COLORS[0])
    axes[1].set_xticks([1, 3, 6])
    style(axes[1], "autograd save volume", "loop rounds", "sum across saves (kib), batch 32")
    save(fig, "resources")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5), layout="constrained")
    history = manifest["history"]
    axes[0].plot(range(1, len(history) + 1), [row["validation_nmse"] for row in history], color=COLORS[0])
    for boundary in (100, 200, 300, 400):
        axes[0].axvline(boundary + 1, color="#89968f", linewidth=0.8, linestyle="--")
    axes[0].set_yscale("log")
    style(axes[0], "released training run", "epoch", "validation nmse")
    labels = {"trained": "three rounds", "one_round": "one round", "six_rounds": "six rounds",
              "no_messages": "no messages", "uniform_gates": "uniform gates"}
    for (condition, label), color in zip(labels.items(), COLORS):
        rows = [row for row in benchmark["quality"] if row["condition"] == condition]
        axes[1].plot([r["state_scale"] for r in rows], [r["nmse"] for r in rows], marker="o",
                     color=color, label=label)
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_yscale("log")
    style(axes[1], "fixed-checkpoint interventions", "state scale", "test nmse")
    save(fig, "learning")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.1), layout="constrained", sharey=True)
    names = ["one_round", "no_messages", "uniform_gates"]
    for ax, split in zip(axes, ("standard", "scaled")):
        baseline = {r["seed"]: r["test_nmse"][split] for r in paired if r["condition"] == "three_rounds"}
        for index, name in enumerate(names):
            values = [r["test_nmse"][split] - baseline[r["seed"]] for r in paired if r["condition"] == name]
            ax.scatter([index] * len(values), values, color=COLORS[index], alpha=0.6, s=26)
            ax.scatter([index], [mean(values)], color=COLORS[index], marker="_", s=260, linewidth=2)
        ax.axhline(0, color="#55615c", linewidth=0.8)
        ax.set_xticks(range(3), [name.replace("_", " ") for name in names])
        style(ax, "1.0× state scale" if split == "standard" else "1.5× state scale",
              "paired retraining condition", "nmse minus three-round control")
    save(fig, "paired")


if __name__ == "__main__":
    main()
