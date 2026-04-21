# Self-Pruning Neural Network Report

## Goal

The case study asks for a feed-forward CIFAR-10 classifier that learns to prune itself during training rather than relying on a separate post-training pruning step.

I approached that by replacing the standard linear layers with a custom gated version. Each weight gets a learnable gate score, the gate score is passed through a sigmoid, and the resulting gate value multiplies the weight before the linear projection is applied. If a gate becomes very small, that connection effectively disappears.

## Model and Pruning Mechanism

The network is a compact multilayer perceptron:

```text
3072 -> 1024 -> 512 -> 10
```

The image is flattened inside the model, then passed through two hidden layers with ReLU activations and dropout.

The key custom component is `PrunableLinear`:

- it stores `weight`, `bias`, and `gate_scores`
- `gate_scores` has the same shape as the weight matrix
- the forward pass computes `gates = sigmoid(gate_scores)`
- the effective weight becomes `weight * gates`
- the final output is produced with `torch.nn.functional.linear`

This keeps the layer fully differentiable, so gradients flow through both the original weights and the gate parameters.

## Why the Gate Penalty Encourages Sparsity

The sparsity term is the sum of all sigmoid gate values across the network:

```text
Total Loss = Classification Loss + lambda * Sparsity Loss
```

Since the sigmoid outputs are always non-negative, this behaves like an L1 penalty on the effective gate activations.

That matters because L1-style penalties do not just shrink everything a little bit. They tend to push many values down toward zero while letting a smaller set remain useful. In this project, that means the model is rewarded for closing gates on connections that are not helping much, which creates sparsity directly during training.

## Training Setup

For the checked-in results, I used a deterministic sweep with:

- CIFAR-10 from `torchvision.datasets`
- normalization with standard CIFAR-10 mean and standard deviation
- Adam optimizer
- reporting threshold `1e-2`
- `15` epochs
- batch size `64`
- train subset `4096`
- test subset `1000`

I also changed two practical settings to make pruning visible within this smaller runtime budget:

- gate init mean `0.5` instead of starting very open
- gate-score learning-rate multiplier `15`

The exact command that produced the current checked-in results was:

```bash
python sweep.py --epochs 15 --batch-size 64 --train-subset 4096 --test-subset 1000 --lambdas 2e-4 5e-4 1e-3 --gate-init-mean 0.5 --gate-lr-multiplier 15 --device cpu
```

These are still quick validation runs, not full-dataset benchmark numbers, but they are enough to show the intended sparsity-versus-accuracy trade-off clearly.

## Results

<!-- SWEEP_RESULTS_START -->
| Lambda | Test Accuracy | Sparsity Level (%) |
| --- | ---: | ---: |
| 2e-04 | 40.90 | 93.84 |
| 5e-04 | 37.10 | 98.09 |
| 1e-03 | 34.20 | 99.33 |
<!-- SWEEP_RESULTS_END -->

The pattern is what I would expect from this objective:

- the smallest lambda keeps the best accuracy
- stronger lambda values push far more gates below the pruning threshold
- that extra sparsity comes with a steady drop in classification accuracy

So the self-pruning mechanism is doing the right kind of trade-off: more regularization produces a smaller effective network, but also makes the classifier less expressive.

## Interpreting the Saved Artifacts

There are two important artifact types in the repository.

First, the best validation checkpoint:

- checkpoint: `outputs/checkpoints/best.pt`
- eval summary: `outputs/metrics/best_eval.json`
- histogram: `outputs/plots/best_gate_hist.png`

This is the highest-accuracy saved model from the `lambda=2e-4` run. It comes from epoch `12`, where validation accuracy reached `41.30%`.

Second, the final sparse endpoint that matches the first row of the table:

- final summary: `outputs/metrics/final_sparse_summary.json`
- final histogram: `outputs/plots/final_sparse_gate_hist.png`

This corresponds to the last epoch of the same run and records:

- `40.90%` test accuracy
- `93.84%` sparsity

Keeping both is useful because they answer slightly different questions. The best checkpoint shows the best validation accuracy reached during training, while the final sparse endpoint shows the final state of the pruning process that is actually reported in the sweep table.

## What I Observed

One interesting behavior in these runs is that thresholded sparsity stays low for much of training and then jumps sharply near the end. That is why the best checkpoint can still show `0.00%` sparsity under the strict `1e-2` threshold even though its gates are already very small overall.

In the saved evaluation for `best.pt`, the gates are already close to the threshold:

- mean gate value `0.01395`
- minimum gate value `0.01190`
- `99.93%` of gates below `0.1`
- `99.88%` of gates below `0.05`

By the final epoch, enough of those gates move below `0.01` that the reported sparsity becomes `93.84%`.

## Takeaway

The implementation behaves as intended: the model learns both classification weights and pruning gates in one training loop, and the sweep shows a clear sparsity-versus-accuracy trade-off.

If I were extending this beyond the current submission, the next thing I would try is a finer lambda search between `2e-4` and `5e-4`, because that looks like the most promising range for a better balance between compression and accuracy.
