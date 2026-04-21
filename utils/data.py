from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from config import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATA_DIR,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    QUICK_TEST_SUBSET,
    QUICK_TRAIN_SUBSET,
    resolve_path,
)
from torchvision import datasets, transforms


def build_cifar10_transform() -> transforms.Compose:
    """Create the standard preprocessing pipeline for CIFAR-10."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ]
    )


def _maybe_subset_dataset(dataset: Dataset, subset_size: int | None, seed: int) -> Dataset:
    if subset_size is None or subset_size >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:subset_size].tolist()
    return Subset(dataset, indices)


def get_cifar10_loaders(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    quick: bool = False,
    train_subset: int | None = None,
    test_subset: int | None = None,
    seed: int = DEFAULT_SEED,
    download: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """Build deterministic train and test dataloaders for CIFAR-10."""
    resolved_data_dir = resolve_path(data_dir)
    resolved_data_dir.mkdir(parents=True, exist_ok=True)

    if quick:
        train_subset = train_subset if train_subset is not None else QUICK_TRAIN_SUBSET
        test_subset = test_subset if test_subset is not None else QUICK_TEST_SUBSET

    transform = build_cifar10_transform()
    train_dataset = datasets.CIFAR10(root=resolved_data_dir, train=True, transform=transform, download=download)
    test_dataset = datasets.CIFAR10(root=resolved_data_dir, train=False, transform=transform, download=download)

    train_dataset = _maybe_subset_dataset(train_dataset, train_subset, seed)
    test_dataset = _maybe_subset_dataset(test_dataset, test_subset, seed + 1)

    loader_generator = torch.Generator().manual_seed(seed)
    common_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=loader_generator,
        **common_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **common_kwargs,
    )
    return train_loader, test_loader
