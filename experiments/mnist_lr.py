#!/usr/bin/env python3
"""
Digits + Logistic Regression — Data Shapley Experiment
=======================================================
Reproduces the simplest experiment from:
  "Data Shapley: Equitable Valuation of Data for Machine Learning"
  Ghorbani & Zou, ICML 2019.

The experiment:
  1. Load a digit classification dataset (MNIST or sklearn digits).
  2. Compute TMC-Shapley data values using logistic regression.
  3. Remove data in order of Shapley value (lowest first, highest first).
  4. Plot test accuracy vs. fraction of data removed.

Expected result:
  - Removing low-value points preserves or improves accuracy.
  - Removing high-value points causes accuracy to drop sharply.

Usage:
  python experiments/mnist_lr.py                    # uses sklearn digits (offline)
  python experiments/mnist_lr.py --dataset mnist    # uses MNIST (needs network)
  python experiments/mnist_lr.py --samples 500 --iterations 200
"""

import sys
import os
import argparse
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from datashapley.tmc_shapley import tmc_shapley
from datashapley.utils import (
    remove_low_value_data,
    remove_high_value_data,
    plot_removal_experiment,
    plot_shapley_histogram,
)


def load_digits_data(n_samples: int = 1500, random_state: int = 42):
    """Load sklearn's built-in digits dataset (8x8 images, 0-9).

    No network required — works entirely offline.
    """
    from sklearn.datasets import load_digits

    print(f"Loading sklearn digits ({n_samples} samples)...")
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.float32) / 16.0  # scale to [0, 1]
    y = y.astype(int)

    # Subsampling
    rng = np.random.RandomState(random_state)
    n_total = len(X)
    if n_samples < n_total:
        indices = rng.choice(n_total, size=n_samples, replace=False)
        X, y = X[indices], y[indices]

    # Train (50%) / Val (25%) / Test (25%)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=1 / 3, random_state=random_state, stratify=y_temp
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    return X_train, y_train, X_val, y_val, X_test, y_test


def load_mnist_subset(n_samples: int = 1000, random_state: int = 42):
    """Load MNIST via OpenML (requires network).
    
    Falls back to sklearn digits if network is unavailable.
    """
    try:
        from sklearn.datasets import fetch_openml

        print(f"Loading MNIST ({n_samples} samples)...")
        X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
        X = X.astype(np.float32) / 255.0
        y = y.astype(int)

        rng = np.random.RandomState(random_state)
        indices = rng.choice(len(X), size=n_samples, replace=False)
        X, y = X[indices], y[indices]

        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=0.25, random_state=random_state, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=1 / 3, random_state=random_state, stratify=y_temp
        )

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

        print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        return X_train, y_train, X_val, y_val, X_test, y_test

    except Exception as e:
        print(f"MNIST download failed: {e}")
        print("Falling back to sklearn digits (offline)...")
        return load_digits_data(n_samples=n_samples, random_state=random_state)


def run_experiment(args):
    # ---- 1. Load data ----
    if args.dataset == "mnist":
        X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_subset(
            n_samples=args.samples, random_state=args.seed
        )
    else:
        X_train, y_train, X_val, y_val, X_test, y_test = load_digits_data(
            n_samples=args.samples, random_state=args.seed
        )

    # ---- 2. Define model ----
    model = LogisticRegression(
        solver="lbfgs",
        max_iter=500,
        random_state=args.seed,
        C=1.0,
    )

    # ---- 3. Baseline ----
    model.fit(X_train, y_train)
    baseline_acc = model.score(X_test, y_test)
    print(f"\nBaseline accuracy (full training set): {baseline_acc:.4f}")

    # ---- 4. Compute TMC-Shapley values ----
    print(f"\nComputing TMC-Shapley values ({args.iterations} iterations)...")
    t_start = time.time()

    shapley_values = tmc_shapley(
        model,
        X_train, y_train,
        X_val, y_val,
        n_iterations=args.iterations,
        metric="accuracy",
        performance_tolerance=0.01,
        random_state=args.seed,
        verbose=True,
    )

    elapsed = time.time() - t_start
    print(f"Done in {elapsed:.1f}s ({elapsed / args.iterations:.2f}s/iter)")

    # ---- 5. Analyze Shapley values ----
    print(f"\nShapley value stats:")
    print(f"  Mean:   {shapley_values.mean():.6f}")
    print(f"  Std:    {shapley_values.std():.6f}")
    print(f"  Min:    {shapley_values.min():.6f}")
    print(f"  Max:    {shapley_values.max():.6f}")
    print(f"  % < 0:  {(shapley_values < 0).mean() * 100:.1f}%")

    os.makedirs("outputs", exist_ok=True)
    np.save("outputs/shapley_values.npy", shapley_values)
    print("Saved Shapley values to outputs/shapley_values.npy")

    plot_shapley_histogram(shapley_values, save_path="outputs/shapley_histogram.png")

    # ---- 6. Removal experiment ----
    print("\nRunning removal experiment...")
    removal_fractions = np.arange(0.0, 0.51, 0.05)

    low_value_perfs = []
    high_value_perfs = []
    random_perfs = []

    rng = np.random.RandomState(args.seed)

    for frac in removal_fractions:
        n_remove = int(len(X_train) * frac)

        # Low-value removal
        X_low, y_low = remove_low_value_data(X_train, y_train, shapley_values, frac)
        m = LogisticRegression(
            solver="lbfgs", max_iter=500,
            random_state=args.seed
        )
        m.fit(X_low, y_low)
        low_value_perfs.append(m.score(X_test, y_test))

        # High-value removal
        X_high, y_high = remove_high_value_data(X_train, y_train, shapley_values, frac)
        m = LogisticRegression(
            solver="lbfgs", max_iter=500,
            random_state=args.seed
        )
        m.fit(X_high, y_high)
        high_value_perfs.append(m.score(X_test, y_test))

        # Random removal
        rand_idx = rng.choice(len(X_train), size=n_remove, replace=False)
        keep = np.ones(len(X_train), dtype=bool)
        keep[rand_idx] = False
        m = LogisticRegression(
            solver="lbfgs", max_iter=500,
            random_state=args.seed
        )
        m.fit(X_train[keep], y_train[keep])
        random_perfs.append(m.score(X_test, y_test))

        print(f"  Removed {frac:.0%}: "
              f"low={low_value_perfs[-1]:.4f} "
              f"high={high_value_perfs[-1]:.4f} "
              f"rand={random_perfs[-1]:.4f}")

    # ---- 7. Plot ----
    plot_removal_experiment(
        removal_fractions,
        low_value_perfs,
        high_value_perfs,
        random_perfs,
        save_path="outputs/removal_experiment.png",
    )

    # ---- 8. Summary ----
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Dataset:                              {args.dataset}")
    print(f"  Samples:                              {args.samples}")
    print(f"  Iterations:                           {args.iterations}")
    print(f"  Baseline accuracy (full data):        {baseline_acc:.4f}")
    print(f"  After removing 10% lowest-value:      {low_value_perfs[2]:.4f}")
    print(f"  After removing 10% highest-value:     {high_value_perfs[2]:.4f}")
    print(f"  After removing 10% random:            {random_perfs[2]:.4f}")
    print(f"  After removing 30% lowest-value:      {low_value_perfs[6]:.4f}")
    print(f"  After removing 30% highest-value:     {high_value_perfs[6]:.4f}")
    print(f"  After removing 30% random:            {random_perfs[6]:.4f}")
    print(f"\n  Outputs saved in:                      outputs/")

    return shapley_values, low_value_perfs, high_value_perfs, random_perfs


def main():
    parser = argparse.ArgumentParser(
        description="Data Shapley: digit classification experiment"
    )
    parser.add_argument(
        "--dataset", type=str, default="digits",
        choices=["digits", "mnist"],
        help="Dataset: 'digits' (offline, sklearn) or 'mnist' (needs network)"
    )
    parser.add_argument(
        "--samples", type=int, default=500,
        help="Number of samples (default: 500)"
    )
    parser.add_argument(
        "--iterations", type=int, default=200,
        help="TMC-Shapley Monte Carlo iterations (default: 200)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Data Shapley Reproduction")
    print(f"  Dataset:    {args.dataset}")
    print(f"  Samples:    {args.samples}")
    print(f"  Iterations: {args.iterations}")
    print(f"  Seed:       {args.seed}")
    print("=" * 60)

    run_experiment(args)


if __name__ == "__main__":
    main()
