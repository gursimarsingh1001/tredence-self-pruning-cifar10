from __future__ import annotations

from torch import Tensor, nn

from models.prunable_layers import compute_total_sparsity_loss


def get_classification_loss() -> nn.Module:
    """Return the classification objective used for CIFAR-10 training."""
    return nn.CrossEntropyLoss()


def compute_sparsity_loss(model: nn.Module) -> Tensor:
    """Compute the sparsity penalty across all prunable layers."""
    return compute_total_sparsity_loss(model)


def compute_total_loss(
    logits: Tensor,
    targets: Tensor,
    model: nn.Module,
    lambda_sparsity: float,
    criterion: nn.Module | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Combine classification and sparsity losses into the training objective."""
    criterion = criterion if criterion is not None else get_classification_loss()
    classification_loss = criterion(logits, targets)
    sparsity_loss = compute_sparsity_loss(model)
    total_loss = classification_loss + lambda_sparsity * sparsity_loss
    return classification_loss, sparsity_loss, total_loss
