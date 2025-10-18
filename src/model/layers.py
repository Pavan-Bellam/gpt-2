"""
Custom neural network layers for GPT model.

This module contains implementations of fundamental building blocks:
- GELU activation function
- Layer normalization
- Feed-forward network
"""

import torch
import torch.nn as nn
from typing import Dict, Any


class GELU(nn.Module):
    """
    Gaussian Error Linear Unit (GELU) activation function.

    GELU is a smooth activation function that outperforms ReLU in many
    transformer-based models. It's defined as:
    GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
    """

    def __init__(self):
        super().__init__()
        self.sqrt_2_over_pi = torch.sqrt(torch.tensor(2.0 / torch.pi))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply GELU activation.

        Args:
            x: Input tensor of any shape

        Returns:
            Activated tensor with same shape as input
        """
        return 0.5 * x * (1 + torch.tanh(
            self.sqrt_2_over_pi * (x + 0.044715 * torch.pow(x, 3))
        ))


class LayerNorm(nn.Module):
    """
    Layer Normalization module.

    Normalizes inputs across the feature dimension with learnable
    scale and shift parameters. Improves training stability and convergence.

    Args:
        d_model: Dimension of the model (feature dimension)
        eps: Small constant for numerical stability (default: 1e-6)
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d_model))
        self.shift = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply layer normalization.

        Args:
            x: Input tensor of shape (..., d_model)

        Returns:
            Normalized tensor with same shape as input
        """
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        normalized = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * normalized + self.shift


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.

    Two-layer MLP with GELU activation. Expands to 4x the embedding dimension
    in the hidden layer, then projects back to the original dimension.

    Architecture: Linear(d_model -> 4*d_model) -> GELU -> Linear(4*d_model -> d_model)

    Args:
        cfg: Configuration dictionary containing 'embed_dim'
    """

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        embed_dim = cfg["embed_dim"]

        self.layers = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply feed-forward transformation.

        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)

        Returns:
            Transformed tensor with same shape as input
        """
        return self.layers(x)
