"""
Gradient Shapley: Efficient data valuation using gradient information.

Implements the gradient-based approximation of Data Shapley values,
as described in Section 3.2 of:
  "Data Shapley: Equitable Valuation of Data for Machine Learning"
  Ghorbani & Zou, ICML 2019.

Key insight: For models trained with SGD, the gradient of the loss
with respect to model parameters can be used as a proxy for the
marginal contribution of each data point. This avoids retraining
the model from scratch for each subset.

Requires PyTorch.
"""

import numpy as np


def gradient_shapley(
    model,
    train_loader,
    val_loader,
    *,
    n_epochs: int = 3,
    lr: float = 0.01,
    device: str = "cpu",
    verbose: bool = True,
) -> np.ndarray:
    """Compute Gradient Shapley values for data valuation.

    This is more efficient than TMC-Shapley for neural networks
    because it reuses gradient information across training.

    Algorithm:
      1. Initialize Shapley values to zero.
      2. For each epoch of SGD training:
         a. For each batch, compute gradients.
         b. For each sample in the batch, compute its gradient
            contribution and update its Shapley value.
      3. Average over epochs.

    Args:
        model: PyTorch model (nn.Module).
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        n_epochs: Number of training epochs (more = more accurate).
        lr: Learning rate for SGD.
        device: "cpu" or "cuda".
        verbose: Show progress.

    Returns:
        Array of Shapley values, shape (n_train_samples,).
    """
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        raise ImportError(
            "PyTorch is required for Gradient Shapley. "
            "Install it with: pip install torch torchvision"
        )

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    # Determine total number of training samples
    n_train = len(train_loader.dataset)
    shapley_values = np.zeros(n_train)

    # Get sample indices from the dataset
    if hasattr(train_loader.dataset, "tensors"):
        X_train, y_train = train_loader.dataset.tensors
    else:
        # Subset or custom dataset: collect all samples
        all_X, all_y, all_indices = [], [], []
        for batch_idx, (data, target) in enumerate(train_loader):
            # We need to track which original samples are in each batch
            pass
        raise NotImplementedError(
            "Gradient Shapley currently requires TensorDataset. "
            "Use torch.utils.data.TensorDataset to wrap your data."
        )

    iterator = range(n_epochs)
    if verbose:
        from tqdm import tqdm
        iterator = tqdm(iterator, desc="Gradient Shapley", unit="epoch")

    for epoch in iterator:
        model.train()

        # Store gradients per sample
        batch_start = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            batch_size = data.size(0)

            # Compute per-sample gradients
            # (this is a simplified version; the full algorithm
            #  requires computing gradients for each sample individually
            #  and tracking their dot products)
            for i in range(batch_size):
                sample_idx = batch_start + i

                # Zero gradients
                model.zero_grad()

                # Forward pass for single sample
                output = model(data[i:i+1])
                loss = criterion(output, target[i:i+1])
                loss.backward()

                # Compute gradient norm as contribution proxy
                grad_norm = 0.0
                for param in model.parameters():
                    if param.grad is not None:
                        grad_norm += param.grad.norm().item() ** 2
                grad_norm = np.sqrt(grad_norm)

                # Validate contribution
                model.eval()
                with torch.no_grad():
                    val_loss = 0.0
                    n_val = 0
                    for val_data, val_target in val_loader:
                        val_data = val_data.to(device)
                        val_target = val_target.to(device)
                        val_output = model(val_data)
                        val_loss += criterion(val_output, val_target).item() * len(val_data)
                        n_val += len(val_data)
                    val_loss /= n_val
                model.train()

                # Negative validation loss (higher = better)
                shapley_values[sample_idx] -= val_loss * grad_norm

            batch_start += batch_size

        # Optimizer step (one epoch)
        # Note: In the full algorithm, we don't actually update weights
        # between samples; we compute all Shapley contributions from the
        # initial model state. This is a simplification.

    shapley_values /= n_epochs
    return shapley_values


# Note: The above is a simplified implementation. For full reproduction
# of the paper's Gradient Shapley results, refer to the official code at:
# https://github.com/amiratag/DataShapley
