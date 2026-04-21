from __future__ import annotations

from pathlib import Path

from config import RUNTIME_DIRS

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from torch import nn

from models.prunable_layers import collect_gate_tensors


def flatten_gate_values(model: nn.Module) -> np.ndarray:
    """Flatten all sigmoid gate values into a single NumPy array."""
    gate_tensors = collect_gate_tensors(model)
    if not gate_tensors:
        return np.array([], dtype=np.float32)
    return np.concatenate([gate.detach().cpu().numpy().ravel() for gate in gate_tensors])


def save_gate_histogram(
    model: nn.Module,
    path: str | Path,
    bins: int = 50,
    title: str = "Gate Value Distribution",
) -> Path:
    """Save a histogram showing the final gate distribution of a model."""
    histogram_path = Path(path)
    histogram_path.parent.mkdir(parents=True, exist_ok=True)

    gate_values = flatten_gate_values(model)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(gate_values, bins=bins, color="#2563eb", alpha=0.9, edgecolor="black")
    ax.set_title(title)
    ax.set_xlabel("Gate value")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(histogram_path)
    plt.close(fig)
    return histogram_path
