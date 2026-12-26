"""Register the two fish point sets and plot the before/after alignment."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from probreg import clusterreg


if __name__ == "__main__":
    data = Path(__file__).resolve().parent
    source = np.loadtxt(data / "fish_source.txt")
    target = np.loadtxt(data / "fish_target.txt")
    transform = clusterreg.registration_clusterreg(source, target)
    result = transform.transform(source)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    for ax, points, title in zip(axes, (source, result), ("Input", "ClusterReg")):
        ax.scatter(*target.T, s=16, facecolors="none", edgecolors="tab:blue", label="Target")
        ax.scatter(*points.T, s=5, color="tab:orange", label="Source")
        ax.set_aspect("equal")
        ax.set_title(title)
    axes[0].legend()
    fig.tight_layout()
    plt.show()
