"""
Transformer block implementation with self-attention and feed-forward layers.
"""

import torch
import torch.nn as nn
from typing import Dict, Any

from src.model.attention import MultiHeadAttention
from src.model.layers import FeedForward, LayerNorm


class TransformerBlock(nn.Module):
    """
    Single transformer block with pre-layer normalization.

    Architecture:
        x -> LayerNorm -> MultiHeadAttention -> Dropout -> Add & Residual
          -> LayerNorm -> FeedForward -> Dropout -> Add & Residual

    Uses pre-layer normalization (LayerNorm before each sublayer) which
    often leads to more stable training than post-layer normalization.

    Args:
        cfg: Configuration dictionary containing:
            - context_length: Maximum sequence length
            - embed_dim: Embedding dimension
            - n_heads: Number of attention heads
            - dropout: Dropout probability
            - qkv_bias: Whether to use bias in attention projections
    """

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()

        # Multi-head self-attention
        self.attention = MultiHeadAttention(
            seq_len=cfg["context_length"],
            d_in=cfg["embed_dim"],
            d_out=cfg["embed_dim"],
            n_heads=cfg["n_heads"],
            dropout=cfg["dropout"],
            qkv_bias=cfg["qkv_bias"]
        )

        # Feed-forward network
        self.feed_forward = FeedForward(cfg)

        # Layer normalization
        self.layer_norm1 = LayerNorm(cfg["embed_dim"])
        self.layer_norm2 = LayerNorm(cfg["embed_dim"])

        # Dropout for residual connections
        self.dropout = nn.Dropout(cfg["dropout"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply transformer block.

        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)

        Returns:
            Output tensor of shape (batch_size, seq_len, embed_dim)
        """
        # Self-attention with pre-layer norm and residual connection
        residual = x
        x = self.layer_norm1(x)
        x = self.attention(x)
        x = self.dropout(x)
        x = x + residual

        # Feed-forward with pre-layer norm and residual connection
        residual = x
        x = self.layer_norm2(x)
        x = self.feed_forward(x)
        x = self.dropout(x)
        x = x + residual

        return x
