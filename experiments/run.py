#!/usr/bin/env python3
"""
Data Shapley — quick reproduction experiment.

Uses sklearn digits (offline, no downloads needed).
Small training set so each data point matters more.

Usage:
  python experiments/run.py
  python experiments/run.py --samples 300 --iterations 300
"""

import sys, os, argparse, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from datashapley.tmc_shapley import tmc_shapley
from datashapley.utils import (
    remove_low_value_data, remove_high_value_data,
    plot_removal_experiment, plot_shapley_histogram,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=200,
                        help="Training samples (default: 200)")
    parser.add_argument("--iterations", type=int, default=300,
                        help="TMC iterations (default: 300)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=" * 60)
    print(f"Data Shapley — Digits Classification")
    print(f"  Train samples: {args.samples}")
    print(f"  TMC iterations: {args.iterations}")
    print("=" * 60)

    # ---- Load data ----
    rng = np.random.RandomState(args.seed)
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.float32) / 16.0

    # Split: test (30%), rest for train/val
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.3, random_state=args.seed, stratify=y
    )

    # Sub-sample training
    idx = rng.choice(len(X_rest), size=args.samples, replace=False)
    X_chosen = X_rest[idx]
    y_chosen = y_rest[idx]

    # Train/val split (70/30 of chosen)
    X_train, X_val, y_train, y_val = train_test_split(
        X_chosen, y_chosen, test_size=0.3,
        random_state=args.seed, stratify=y_chosen
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # ---- Baseline ----
    model = LogisticRegression(solver="lbfgs", max_iter=500, random_state=args.seed)
    model.fit(X_train, y_train)
    baseline = model.score(X_test, y_test)
    print(f"\n  Baseline accuracy: {baseline:.4f}")

    # ---- Compute Shapley values ----
    print(f"\n  Computing TMC-Shapley...")
    t0 = time.time()
    shapley = tmc_shapley(
        model, X_train, y_train, X_val, y_val,
        n_iterations=args.iterations,
        metric="accuracy",
        performance_tolerance=0.01,
        random_state=args.seed,
        verbose=True,
    )
    dt = time.time() - t0
    print(f"  Done in {dt:.1f}s ({dt/args.iterations:.2f}s/iter)")

    print(f"\n  Shapley stats: mean={shapley.mean():.5f} std={shapley.std():.5f} "
          f"min={shapley.min():.5f} max={shapley.max():.5f}")

    # ---- Removal experiment ----
    print("\n  Removal experiment:")
    fractions = np.arange(0.0, 0.41, 0.05)
    low_perfs, high_perfs, rand_perfs = [], [], []

    for frac in fractions:
        # Low-value removal
        Xl, yl = remove_low_value_data(X_train, y_train, shapley, frac)
        ml = LogisticRegression(solver="lbfgs", max_iter=500, random_state=args.seed)
        ml.fit(Xl, yl)
        low_perfs.append(ml.score(X_test, y_test))

        # High-value removal
        Xh, yh = remove_high_value_data(X_train, y_train, shapley, frac)
        mh = LogisticRegression(solver="lbfgs", max_iter=500, random_state=args.seed)
        mh.fit(Xh, yh)
        high_perfs.append(mh.score(X_test, y_test))

        # Random removal
        n_remove = int(len(X_train) * frac)
        rand_idx = rng.choice(len(X_train), size=n_remove, replace=False)
        keep = np.ones(len(X_train), dtype=bool)
        keep[rand_idx] = False
        mr = LogisticRegression(solver="lbfgs", max_iter=500, random_state=args.seed)
        mr.fit(X_train[keep], y_train[keep])
        rand_perfs.append(mr.score(X_test, y_test))

        print(f"    {frac:.0%}: low={low_perfs[-1]:.4f} "
              f"high={high_perfs[-1]:.4f} rand={rand_perfs[-1]:.4f}")

    # ---- Plot ----
    os.makedirs("outputs", exist_ok=True)
    plot_removal_experiment(
        fractions, low_perfs, high_perfs, rand_perfs,
        save_path="outputs/removal_experiment.png",
    )

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"  Baseline:              {baseline:.4f}")
    print(f"  Remove 10% low-value:  {low_perfs[2]:.4f}")
    print(f"  Remove 10% high-value: {high_perfs[2]:.4f}")
    print(f"  Remove 10% random:     {rand_perfs[2]:.4f}")
    print(f"  Remove 30% low-value:  {low_perfs[6]:.4f}")
    print(f"  Remove 30% high-value: {high_perfs[6]:.4f}")
    print(f"  Remove 30% random:     {rand_perfs[6]:.4f}")


if __name__ == "__main__":
    main()
