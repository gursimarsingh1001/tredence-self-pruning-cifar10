# Self-Pruning CIFAR-10 PyTorch Project

This repository contains my solution for the Tredence self-pruning neural network case study.

The core idea is simple: instead of pruning a trained model afterward, the network learns during training which connections it can afford to suppress. I implemented that by attaching a learnable gate to every weight in each linear layer, then adding a sparsity penalty so the model is encouraged to close unnecessary gates over time.

## What Is Included

- A modular PyTorch implementation with separate model, data, loss, metric, plotting, and training files.
- A standalone fallback script, [main_single_file.py](/D:/AI%20intern%20project/main_single_file.py), in case a one-file submission is preferred.
- Checked-in artifacts that show both the best validation checkpoint and a final sparse endpoint from the sweep.

## Setup

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Main Commands

Train one run:

```bash
python train.py --lambda-sparsity 1e-4 --epochs 15
```

Evaluate a saved checkpoint:

```bash
python evaluate.py --checkpoint outputs/checkpoints/best.pt
```

Run the sweep:

```bash
python sweep.py
```

Use the single-file fallback:

```bash
python main_single_file.py --mode train --lambda-sparsity 1e-4 --epochs 15
python main_single_file.py --mode sweep
```

## Quick Smoke Runs

For fast checks on a smaller subset:

```bash
python train.py --lambda-sparsity 1e-4 --epochs 1 --quick
python sweep.py --epochs 1 --quick
python main_single_file.py --mode train --lambda-sparsity 1e-4 --epochs 1 --quick
```

You can also override the subset sizes directly:

```bash
python train.py --lambda-sparsity 1e-4 --epochs 1 --train-subset 512 --test-subset 256
```

## How the Model Works

- `PrunableLinear` keeps the usual `weight` and `bias`, but also adds a `gate_scores` tensor with the same shape as the weight matrix.
- During the forward pass, `sigmoid(gate_scores)` produces gate values between `0` and `1`.
- The layer uses `weight * gates` instead of the raw weight matrix.
- Training optimizes:

```text
CrossEntropyLoss + lambda_sparsity * sparsity_loss
```

- `sparsity_loss` is the sum of all sigmoid gate values across all prunable layers.
- Reported sparsity is the percentage of gates below the threshold `1e-2`.

The classifier itself is a small MLP:

```text
3072 -> 1024 -> 512 -> 10
```

with ReLU activations and optional dropout.

## Checked-In Results

The checked-in numbers are still lightweight validation runs, not full-dataset benchmark results. I kept them small enough to reproduce on a normal laptop while still showing the sparsity-versus-accuracy trade-off clearly.

The current curated sweep used:

- `15` epochs
- batch size `64`
- train subset `4096`
- test subset `1000`
- lambdas `2e-4`, `5e-4`, and `1e-3`
- gate init mean `0.5`
- gate-score learning-rate multiplier `15`

Exact command:

```bash
python sweep.py --epochs 15 --batch-size 64 --train-subset 4096 --test-subset 1000 --lambdas 2e-4 5e-4 1e-3 --gate-init-mean 0.5 --gate-lr-multiplier 15 --device cpu
```

Current sweep table:

| Lambda | Test Accuracy | Sparsity Level (%) |
| --- | ---: | ---: |
| 2e-04 | 40.90 | 93.84 |
| 5e-04 | 37.10 | 98.09 |
| 1e-03 | 34.20 | 99.33 |

## How To Read the Checked-In Artifacts

There are two slightly different stories in the artifacts, and that is intentional:

- [outputs/checkpoints/best.pt](/D:/AI%20intern%20project/outputs/checkpoints/best.pt) is the best validation checkpoint from the least aggressive run.
- [outputs/metrics/best_eval.json](/D:/AI%20intern%20project/outputs/metrics/best_eval.json) and [outputs/plots/best_gate_hist.png](/D:/AI%20intern%20project/outputs/plots/best_gate_hist.png) describe that checkpoint.
- [outputs/metrics/final_sparse_summary.json](/D:/AI%20intern%20project/outputs/metrics/final_sparse_summary.json) and [outputs/plots/final_sparse_gate_hist.png](/D:/AI%20intern%20project/outputs/plots/final_sparse_gate_hist.png) describe the final epoch of the same sweep member, which is the sparse endpoint that matches the first row of the table exactly.

Why keep both?

The assignment asks for final accuracy and sparsity, but it also makes sense to save the best checkpoint by accuracy. In this project, those are not always the same moment in training. The best checkpoint for `lambda=2e-4` reaches `41.30%` accuracy, but its gates are still slightly above the strict `1e-2` threshold. By the final epoch, the same run reaches `40.90%` accuracy and `93.84%` sparsity.

## Folder Structure

```text
.
|-- README.md
|-- requirements.txt
|-- config.py
|-- train.py
|-- evaluate.py
|-- sweep.py
|-- main_single_file.py
|-- models/
|   |-- __init__.py
|   |-- prunable_layers.py
|   `-- mlp.py
|-- utils/
|   |-- __init__.py
|   |-- data.py
|   |-- losses.py
|   |-- metrics.py
|   |-- plotting.py
|   `-- seed.py
|-- outputs/
|   |-- checkpoints/
|   |-- plots/
|   |-- metrics/
|   |-- sweeps/
|   |-- results.csv
|   `-- summary.md
`-- report/
    `-- report.md
```

## Files To Check First

- Report: [report/report.md](/D:/AI%20intern%20project/report/report.md)
- Sweep table: [outputs/results.csv](/D:/AI%20intern%20project/outputs/results.csv)
- Human-readable sweep summary: [outputs/summary.md](/D:/AI%20intern%20project/outputs/summary.md)
- Best checkpoint eval: [outputs/metrics/best_eval.json](/D:/AI%20intern%20project/outputs/metrics/best_eval.json)
- Final sparse endpoint: [outputs/metrics/final_sparse_summary.json](/D:/AI%20intern%20project/outputs/metrics/final_sparse_summary.json)

## Submission Checklist

- Code location: project root plus [models](/D:/AI%20intern%20project/models) and [utils](/D:/AI%20intern%20project/utils)
- Single-file fallback: [main_single_file.py](/D:/AI%20intern%20project/main_single_file.py)
- Report location: [report/report.md](/D:/AI%20intern%20project/report/report.md)
- Plot location: [outputs/plots](/D:/AI%20intern%20project/outputs/plots)
- Sweep reproduction command:

```bash
python sweep.py --epochs 15 --batch-size 64 --train-subset 4096 --test-subset 1000 --lambdas 2e-4 5e-4 1e-3 --gate-init-mean 0.5 --gate-lr-multiplier 15 --device cpu
```
