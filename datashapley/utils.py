"""
Utility functions for data valuation experiments.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple


def remove_low_value_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    shapley_values: np.ndarray,
    fraction: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove the `fraction` of training data with the lowest Shapley values.

    Args:
        X_train, y_train: Full training data.
        shapley_values: Data valuation scores (higher = more valuable).
        fraction: Fraction of data to remove (e.g., 0.1 = bottom 10%).

    Returns:
        (X_kept, y_kept) — remaining training data.
    """
    n_remove = int(len(X_train) * fraction)
    if n_remove == 0:
        return X_train, y_train

    sorted_indices = np.argsort(shapley_values)  # ascending
    remove_indices = sorted_indices[:n_remove]
    keep_mask = np.ones(len(X_train), dtype=bool)
    keep_mask[remove_indices] = False

    return X_train[keep_mask], y_train[keep_mask]


def remove_high_value_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    shapley_values: np.ndarray,
    fraction: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove the `fraction` of training data with the highest Shapley values."""
    n_remove = int(len(X_train) * fraction)
    if n_remove == 0:
        return X_train, y_train

    sorted_indices = np.argsort(shapley_values)[::-1]  # descending
    remove_indices = sorted_indices[:n_remove]
    keep_mask = np.ones(len(X_train), dtype=bool)
    keep_mask[remove_indices] = False

    return X_train[keep_mask], y_train[keep_mask]


def plot_removal_experiment(
    removal_fractions: list,
    low_value_perfs: list,
    high_value_perfs: list,
    random_perfs: list,
    save_path: Optional[str] = None,
):
    """Reproduce Figure 2 from the Data Shapley paper.

    Shows test accuracy as a function of the fraction of data removed:
    - Removing lowest-value data (should stay high or increase)
    - Removing highest-value data (should drop sharply)
    - Removing random data (baseline)

    Args:
        removal_fractions: Fractions of data removed (e.g., [0.0, 0.05, 0.1, ...]).
        low_value_perfs: Accuracy after removing low-value data at each fraction.
        high_value_perfs: Accuracy after removing high-value data at each fraction.
        random_perfs: Accuracy after removing random data at each fraction.
        save_path: If provided, save the figure to this path.
    """
    plt.figure(figsize=(8, 5.5))

    plt.plot(removal_fractions, low_value_perfs, 'o-',
             label="Remove lowest-value data", color="green", linewidth=2)
    plt.plot(removal_fractions, high_value_perfs, 's-',
             label="Remove highest-value data", color="red", linewidth=2)
    plt.plot(removal_fractions, random_perfs, '^--',
             label="Remove random data", color="gray", linewidth=2)

    plt.xlabel("Fraction of data removed")
    plt.ylabel("Test accuracy")
    plt.title("Data Shapley: Effect of Removing Data by Value")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_shapley_histogram(
    shapley_values: np.ndarray,
    save_path: Optional[str] = None,
):
    """Plot histogram of Shapley values to visualize the distribution."""
    plt.figure(figsize=(8, 4))

    plt.hist(shapley_values, bins=50, edgecolor="black", alpha=0.7)
    plt.axvline(x=0, color="red", linestyle="--", alpha=0.5, label="Zero value")

    plt.xlabel("Shapley value")
    plt.ylabel("Number of data points")
    plt.title("Distribution of Data Shapley Values")
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Histogram saved to {save_path}")

    plt.show()
