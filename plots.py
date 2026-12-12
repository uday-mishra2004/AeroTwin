"""Create EDA and evaluation figures from a completed training run."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TEAL, ORANGE, INK = "#007f78", "#c65d30", "#152a3b"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    folder = args.results
    data = pd.read_csv(folder / "training_data.csv")
    grid = pd.read_csv(folder / "test_predictions.csv")
    history = pd.read_csv(folder / "training_history.csv")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), layout="constrained")
    for group, subset in data.groupby("group"):
        axes[0].scatter(subset.x, subset.t, s=10, label=group)
    axes[0].axhline(0.25, color=INK, linestyle="--", linewidth=1)
    axes[0].set(xlabel="Position x", ylabel="Time t", title="Where the labels are located")
    axes[0].legend(fontsize=8, loc="center")
    axes[1].hist(data.temperature, bins=np.linspace(0, 1, 16), color=TEAL, edgecolor="white")
    axes[1].set(xlabel="Normalized temperature", ylabel="Sample count", title="Temperature distribution")
    fig.savefig(folder / "eda.png", dpi=175)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True, layout="constrained")
    for ax, fraction in zip(axes, (0.10, 0.50, 0.90)):
        time = min(grid.t.unique(), key=lambda value: abs(value - fraction))
        profile = grid[grid.t == time]
        ax.plot(profile.x, profile.exact, color=INK, label="Analytical")
        ax.plot(profile.x, profile.baseline, color=ORANGE, linestyle=":", label="Baseline")
        ax.plot(profile.x, profile.pinn, color=TEAL, linestyle="--", label="PINN")
        ax.set(xlabel="Position x", title=f"t = {time:.3f}", ylim=(-0.08, 1.05))
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Normalized temperature")
    axes[0].legend(fontsize=8)
    fig.savefig(folder / "profiles.png", dpi=175)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), sharey=True, layout="constrained")
    errors = [(grid[name] - grid.exact).abs().to_numpy().reshape(60, 60).T
              for name in ("baseline", "pinn")]
    vmax = max(error.max() for error in errors)
    for ax, label, error in zip(axes, ("Baseline", "PINN"), errors):
        plot = ax.imshow(error, origin="lower", extent=(0, 1, 0, 1), aspect="auto",
                         vmin=0, vmax=vmax, cmap="magma")
        ax.axhline(0.25, color="white", linewidth=1, linestyle="--")
        ax.set(xlabel="Position x", title=label)
    axes[0].set_ylabel("Time t")
    fig.colorbar(plot, ax=axes, label="Absolute temperature error")
    fig.savefig(folder / "error_maps.png", dpi=175)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
    for name, color in [("Baseline", ORANGE), ("PINN", TEAL)]:
        rows = history[history.model == name]
        ax.semilogy(rows.step, rows.label_mse, color=color, label=f"{name} label MSE")
    rows = history[history.model == "PINN"]
    ax.semilogy(rows.step, rows.physics_mse, color=TEAL, linestyle="--", label="PINN residual MSE")
    ax.set(xlabel="Optimizer step", ylabel="Mean squared error", title="Training losses")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.savefig(folder / "training.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()

