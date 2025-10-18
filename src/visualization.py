"""
Visualization utilities for training metrics.
"""

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from typing import List, Union
import torch


def plot_losses(
    epochs: Union[torch.Tensor, List[float]],
    train_losses: List[float],
    val_losses: List[float],
    tokens_seen: List[int],
    save_path: str = None
) -> None:
    """
    Plot training and validation losses.

    Creates a dual-axis plot showing losses over epochs and tokens seen.

    Args:
        epochs: Epoch values for x-axis
        train_losses: List of training loss values
        val_losses: List of validation loss values
        tokens_seen: List of total tokens processed at each evaluation
        save_path: Optional path to save the figure (default: None, shows plot)

    Example:
        >>> plot_losses(
        ...     epochs=[1, 2, 3],
        ...     train_losses=[2.5, 2.1, 1.8],
        ...     val_losses=[2.6, 2.2, 1.9],
        ...     tokens_seen=[10000, 20000, 30000]
        ... )
    """
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Plot losses on primary y-axis
    ax1.plot(epochs, train_losses, label="Train Loss", color="blue", linewidth=2)
    ax1.plot(epochs, val_losses, label="Validation Loss", color="red", linewidth=2)

    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.legend(loc="upper right", fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Force integer epoch ticks
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Secondary x-axis for tokens seen
    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)  # Invisible plot for alignment
    ax2.set_xlabel("Tokens Seen", fontsize=12)

    plt.title("Training and Validation Loss", fontsize=14, fontweight="bold")
    fig.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    else:
        plt.show()


def plot_training_progress(
    train_losses: List[float],
    val_losses: List[float],
    save_path: str = None
) -> None:
    """
    Plot simple training progress without epoch information.

    Args:
        train_losses: List of training loss values
        val_losses: List of validation loss values
        save_path: Optional path to save the figure (default: None, shows plot)
    """
    plt.figure(figsize=(10, 6))

    steps = range(len(train_losses))
    plt.plot(steps, train_losses, label="Train Loss", color="blue", linewidth=2)
    plt.plot(steps, val_losses, label="Validation Loss", color="red", linewidth=2)

    plt.xlabel("Evaluation Step", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.title("Training Progress", fontsize=14, fontweight="bold")
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
