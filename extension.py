"""Task 4 extension: replay saved classifier states on the Iris petal plane.

The supplied ``learning_states.npz`` contains a 3-class logistic model
(``weights`` shape ``(301, 2, 3)``, ``biases`` shape ``(301, 3)``) trained on
standardised petal length and petal width.  This script replays three saved
states and plots the supplied accuracy history without retraining.
"""
from pathlib import Path
import argparse
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame, CLASS_NAMES


def load_history(path):
    history = {"epoch": [], "train_accuracy": [], "val_accuracy": []}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            history["epoch"].append(int(float(row["epoch"])))
            history["train_accuracy"].append(float(row["train_accuracy"]))
            history["val_accuracy"].append(float(row["val_accuracy"]))
    return {key: np.asarray(value) for key, value in history.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    iris = load_iris()
    X = iris.data[:, 2:4]
    y = iris.target

    # Exactly the split and scaler used by main.py.
    train, _ = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X[train])

    states = np.load(args.data / "learning_states.npz")
    weights = states["weights"]
    biases = states["biases"]
    history = load_history(args.data / "learning_history.csv")

    xx, yy = np.meshgrid(
        np.linspace(0.6, 7.3, 160),
        np.linspace(-0.1, 2.8, 120),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    shape = xx.shape

    epochs = [0, 15, 300]
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 4.4),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for ax, epoch in zip(axes, epochs):
        state = (weights[epoch], biases[epoch], scaler)
        draw_frame(ax, state, grid, shape, X, y)
        val = history["val_accuracy"][epoch] * 100
        ax.set_title(f"Epoch {epoch}  ·  validation {val:.1f}%", fontsize=10)
        if epoch != epochs[0] and ax.get_legend() is not None:
            ax.get_legend().remove()
    axes[0].legend(loc="upper left", fontsize=8, title="Observed species")
    fig.suptitle(
        "Replaying saved classifier states: the boundary moves, the flowers do not",
        fontsize=12,
    )
    fig.savefig(args.out / "learning_replay.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    ax.plot(
        history["epoch"],
        history["train_accuracy"],
        color="#2E6FBB",
        linewidth=1.8,
        label="Training examples",
    )
    ax.plot(
        history["epoch"],
        history["val_accuracy"],
        color="#D9792B",
        linewidth=1.6,
        linestyle="--",
        label="Validation examples",
    )
    for epoch in epochs:
        ax.axvline(epoch, color="#9AA4B0", linewidth=0.8, linestyle=":")
        ax.scatter(
            epoch,
            history["val_accuracy"][epoch],
            color="#D9792B",
            s=22,
            zorder=3,
        )
    ax.set_xlabel("Epoch (one pass through the training examples)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.2, 1.02)
    ax.set_xlim(0, 300)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Accuracy of the saved states", fontsize=11)
    fig.savefig(args.out / "learning_accuracy.png", dpi=180)
    plt.close(fig)

    print("SAVED learning_replay")
    print("SAVED learning_accuracy")


if __name__ == "__main__":
    main()
