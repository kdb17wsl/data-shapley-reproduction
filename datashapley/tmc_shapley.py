"""
TMC-Shapley: Truncated Monte Carlo Shapley for data valuation.

Implements Algorithm 1 from:
  "Data Shapley: Equitable Valuation of Data for Machine Learning"
  Ghorbani & Zou, ICML 2019.

The key insight: Shapley values for training data can be efficiently
approximated by Monte Carlo sampling with a truncation trick -- once
model performance on a random permutation saturates (close to full
dataset performance), remaining points contribute near-zero value.
"""

import numpy as np
from typing import Callable, Optional
from sklearn.base import clone
from tqdm import tqdm


def compute_metric(model, X, y, metric: str = "accuracy") -> float:
    """Compute performance metric for a trained sklearn model."""
    from sklearn.metrics import accuracy_score, f1_score

    y_pred = model.predict(X)
    if metric == "accuracy":
        return accuracy_score(y, y_pred)
    elif metric == "f1":
        return f1_score(y, y_pred, average="macro")
    else:
        return accuracy_score(y, y_pred)


def tmc_shapley(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    n_iterations: int = 300,
    metric: str = "accuracy",
    performance_tolerance: float = 0.001,
    random_state: Optional[int] = None,
    verbose: bool = True,
) -> np.ndarray:
    """Compute TMC-Shapley data values.

    Algorithm (per iteration):
      1. Randomly permute all training samples.
      2. Add samples one by one in the permuted order, retraining the model
         from scratch on the growing subset each time.
      3. Record each new sample's marginal performance gain.
      4. Stop adding when performance is within `performance_tolerance`
         of the full-dataset baseline (the truncation trick).

    Args:
        model: sklearn-compatible classifier (e.g., LogisticRegression).
        X_train: Training features, shape (N, D).
        y_train: Training labels, shape (N,).
        X_val: Validation features for performance measurement.
        y_val: Validation labels.
        n_iterations: Number of random permutations (T). More = more accurate.
        metric: "accuracy" or "f1".
        performance_tolerance: Stop adding data when |perf - full_perf| < this.
        random_state: Seed for reproducibility.
        verbose: Show tqdm progress bar.

    Returns:
        Array of Shapley values, shape (N,).  Higher → more valuable.
        Sum over all points ≈ full_perf − V(∅).
    """
    rng = np.random.RandomState(random_state)
    n_samples = len(X_train)

    # ---- Full-dataset baseline (used for truncation) ----
    full_model = clone(model)
    full_model.fit(X_train, y_train)
    full_perf = compute_metric(full_model, X_val, y_val, metric)

    # ---- Shapley accumulator ----
    shapley_values = np.zeros(n_samples)

    iterator = range(n_iterations)
    if verbose:
        iterator = tqdm(iterator, desc="TMC-Shapley", unit="iter")

    for _ in iterator:
        # 1. Generate a random permutation
        perm = rng.permutation(n_samples)

        previous_perf = 0.0
        subset_indices = []

        for pos, data_idx in enumerate(perm):
            subset_indices.append(data_idx)

            # Check: need at least 2 classes for logistic regression
            sub_y = y_train[subset_indices]
            if len(np.unique(sub_y)) < 2:
                # Can't train — marginal contribution is 0
                shapley_values[data_idx] += 0.0
                continue

            # 2. Train on current subset from scratch
            model_subset = clone(model)
            model_subset.fit(X_train[subset_indices], sub_y)
            current_perf = compute_metric(model_subset, X_val, y_val, metric)

            # 3. Marginal contribution = reward for adding this point
            marginal = current_perf - previous_perf
            shapley_values[data_idx] += marginal

            previous_perf = current_perf

            # 4. Truncation: stop early if performance has saturated
            if abs(current_perf - full_perf) < performance_tolerance:
                break

    # Average over all Monte Carlo runs
    shapley_values /= n_iterations

    return shapley_values
