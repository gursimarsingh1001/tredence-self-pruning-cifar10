from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from models.prunable_layers import collect_gate_tensors


@dataclass
class RunningAverage:
    """Track a streaming average for scalar metrics."""

    total: float = 0.0
    count: int = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += value * n
        self.count += n

    @property
    def average(self) -> float:
        return self.total / self.count if self.count else 0.0


def compute_accuracy(logits: Tensor, targets: Tensor) -> float:
    """Compute accuracy percentage for a batch of logits."""
    predictions = torch.argmax(logits, dim=1)
    correct = (predictions == targets).sum().item()
    return 100.0 * correct / max(targets.size(0), 1)


def count_correct_predictions(logits: Tensor, targets: Tensor) -> int:
    predictions = torch.argmax(logits, dim=1)
    return int((predictions == targets).sum().item())


def create_epoch_record(
    epoch: int,
    train_metrics: dict[str, float],
    test_metrics: dict[str, float],
    lambda_sparsity: float,
) -> dict[str, float]:
    """Create a serializable row of epoch-level metrics."""
    return {
        "epoch": epoch,
        "lambda_sparsity": lambda_sparsity,
        "train_classification_loss": train_metrics["classification_loss"],
        "train_sparsity_loss": train_metrics["sparsity_loss"],
        "train_total_loss": train_metrics["total_loss"],
        "train_accuracy": train_metrics["accuracy"],
        "test_classification_loss": test_metrics["classification_loss"],
        "test_sparsity_loss": test_metrics["sparsity_loss"],
        "test_total_loss": test_metrics["total_loss"],
        "test_accuracy": test_metrics["accuracy"],
        "test_sparsity_percentage": test_metrics["sparsity_percentage"],
    }


def format_epoch_log(
    epoch: int,
    total_epochs: int,
    train_metrics: dict[str, float],
    test_metrics: dict[str, float],
) -> str:
    """Render a compact terminal log line for one epoch."""
    return (
        f"Epoch {epoch:02d}/{total_epochs:02d} | "
        f"cls={train_metrics['classification_loss']:.4f} | "
        f"sparse={train_metrics['sparsity_loss']:.4f} | "
        f"total={train_metrics['total_loss']:.4f} | "
        f"train_acc={train_metrics['accuracy']:.2f}% | "
        f"test_acc={test_metrics['accuracy']:.2f}%"
    )


def save_json(path: str | Path, payload: dict | list[dict]) -> Path:
    resolved_path = Path(path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return resolved_path


def save_csv(path: str | Path, records: list[dict]) -> Path:
    resolved_path = Path(path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(resolved_path, index=False)
    return resolved_path


def make_run_name(lambda_sparsity: float, seed: int) -> str:
    """Generate a stable artifact prefix for one training run."""
    return f"lambda_{lambda_sparsity:.0e}_seed_{seed}"


def summarize_run_result(
    lambda_sparsity: float,
    best_test_accuracy: float,
    sparsity_percentage: float,
    checkpoint_path: Path,
    histogram_path: Path,
) -> dict[str, str | float]:
    """Create a compact serializable summary for one completed run."""
    return {
        "lambda_sparsity": lambda_sparsity,
        "best_test_accuracy": best_test_accuracy,
        "sparsity_percentage": sparsity_percentage,
        "checkpoint_path": str(checkpoint_path),
        "histogram_path": str(histogram_path),
    }


def compute_gate_statistics(model: torch.nn.Module) -> dict[str, float]:
    """Summarize the learned gate distribution for reporting and debugging."""
    gate_tensors = collect_gate_tensors(model)
    if not gate_tensors:
        return {
            "min_gate": 0.0,
            "mean_gate": 0.0,
            "median_gate": 0.0,
            "p10_gate": 0.0,
            "p25_gate": 0.0,
            "pct_below_0.1": 0.0,
            "pct_below_0.05": 0.0,
            "pct_below_0.01": 0.0,
        }

    flattened = np.concatenate([gate.detach().cpu().numpy().ravel() for gate in gate_tensors])
    return {
        "min_gate": float(flattened.min()),
        "mean_gate": float(flattened.mean()),
        "median_gate": float(np.median(flattened)),
        "p10_gate": float(np.percentile(flattened, 10)),
        "p25_gate": float(np.percentile(flattened, 25)),
        "pct_below_0.1": float((flattened < 0.1).mean() * 100.0),
        "pct_below_0.05": float((flattened < 0.05).mean() * 100.0),
        "pct_below_0.01": float((flattened < 0.01).mean() * 100.0),
    }


def ensure_artifacts_exist(paths: Iterable[str | Path]) -> None:
    """Raise an error if any expected artifact file is missing."""
    missing_paths = [str(Path(path)) for path in paths if not Path(path).exists()]
    if missing_paths:
        joined = ", ".join(missing_paths)
        raise FileNotFoundError(f"Expected artifact(s) not found: {joined}")
