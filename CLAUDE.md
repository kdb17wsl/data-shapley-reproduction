# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Reproduction of "Data Shapley: Equitable Valuation of Data for Machine Learning" (Ghorbani & Zou, ICML 2019). The core idea: assign a Shapley value to each training sample quantifying its contribution to model performance. High-value samples are critical; low-value (or negative-value) samples can be removed with minimal loss.

## Environment

```bash
source .venv/bin/activate
```

Dependencies: numpy, scikit-learn, matplotlib, tqdm. Optional: PyTorch + torchvision for `gradient_shapley.py`.

## Running experiments

```bash
# Quick reproduction (offline, no network needed)
python experiments/run.py --samples 200 --iterations 300

# Full experiment with sklearn digits (offline)
python experiments/mnist_lr.py --dataset digits --samples 500 --iterations 200

# MNIST variant (needs network to fetch from OpenML)
python experiments/mnist_lr.py --dataset mnist --samples 1000 --iterations 300
```

Both scripts accept `--seed` (default 42). Outputs go to `outputs/`: `shapley_values.npy`, `shapley_histogram.png`, `removal_experiment.png`.

## Architecture

**`datashapley/tmc_shapley.py`** — The main algorithm. TMC-Shapley (Truncated Monte Carlo Shapley) approximates Shapley values by: (1) generating random permutations of training data, (2) adding samples one-by-one while retraining from scratch at each step, (3) recording each sample's marginal accuracy gain, (4) truncating early when performance saturates near the full-dataset baseline. Returns a shape `(N,)` array where higher = more valuable. Sum of all values ≈ full-dataset performance.

**`datashapley/gradient_shapley.py`** — Gradient-based approximation using PyTorch. Faster for neural networks since it reuses gradient info across training rather than retraining from scratch. Simplified implementation; the docstring notes this and links to the official repo.

**`datashapley/utils.py`** — Three utilities: `remove_low_value_data` / `remove_high_value_data` (filter training sets by Shapley rank), and two matplotlib plotting functions (`plot_removal_experiment` reproduces Figure 2 from the paper).

**`experiments/run.py`** — Simpler entry point. Sub-samples from sklearn digits, computes TMC-Shapley, runs the removal experiment, prints a summary table. Good starting point for understanding the flow.

**`experiments/mnist_lr.py`** — Fuller experiment script supporting both sklearn digits and MNIST (via OpenML). Handles its own data loading and train/val/test splitting. Same core flow: baseline → Shapley → removal experiment → plots.

## Key design details

- The TMC algorithm retrains a **clone** of the sklearn model from scratch on each subset (line 105 of `tmc_shapley.py`). This is correct — Shapley requires measuring marginal contribution to all possible subsets.
- The truncation check (`performance_tolerance`) compares current subset performance against the full-dataset baseline. Once close enough, remaining points in that permutation contribute ~0. This is the key optimization.
- Both experiment scripts use `sys.path.insert(0, ...)` to import from `datashapley/` without installing it as a package. If you add new experiment files, follow the same pattern.
- There is no test suite, no linting config, and no CI in this repo. It's a research reproduction, not a production library.
