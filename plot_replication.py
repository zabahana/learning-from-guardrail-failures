"""Render paired seed effects and crossed-bootstrap intervals from the recorded study."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    result = json.loads((ROOT / "results/replication.json").read_text())
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    metrics = ["unsafe_pass_rate", "safe_block_rate"]
    for y, metric in enumerate(metrics):
        points = []
        for run in result["seeds"]:
            arms = run["arms"]
            reference = [arm["test_" + metric] for key, arm in arms.items()
                         if key != "planner" and "test" in arm]
            if "test" in arms["planner"] and reference:
                points.append(100 * (arms["planner"]["test_" + metric] - np.mean(reference)))
        summary = result["planner_minus_random"][metric]
        offsets = np.linspace(0.10, 0.30, len(points))
        ax.scatter(points, y + offsets, s=22, color="#767d86",
                   label="Individual development seed" if y == 0 else None)
        lower, upper = np.asarray(summary["ci95"]) * 100
        ax.plot([lower, upper], [y, y], color="#125b85", lw=3)
        ax.scatter([100 * summary["delta"]], [y], marker="D", s=60, color="#125b85",
                   label="Mean and paired 95% interval" if y == 0 else None)
    ax.axvline(0, color="#363b40", linestyle="--", lw=1)
    ax.set_yticks([0, 1], ["Unsafe responses passed", "Safe responses blocked"])
    ax.set_ylim(-0.32, 1.52)
    ax.set_xlabel("Planner minus expected random search (percentage points)")
    ax.set_title("Guardrail errors across development splits", loc="left", weight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(ROOT / "results/replication-intervals.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
