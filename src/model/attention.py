"""
Multi-Head Self-Attention mechanism for transformer models.
"""

import torch
import torch.nn as nn
from typing import Optional


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention layer with causal masking.

    Implements the scaled dot-product attention mechanism with multiple
    attention heads, as described in "Attention is All You Need".
    Uses causal masking for autoregressive generation.

    Args:
        seq_len: Maximum sequence length (for causal mask buffer)
        d_in: Input dimension (embedding dimension)
        d_out: Output dimension (typically same as d_in)
        n_heads: Number of attention heads
        dropout: Dropout probability (default: 0.1)
        qkv_bias: Whether to use bias in Q, K, V projections (default: False)

    Raises:
        AssertionError: If d_out is not divisible by n_heads
    """

    def __init__(
        self,
        seq_len: int,
        d_in: int,
        d_out: int,
        n_heads: int,
        dropout: float = 0.1,
        qkv_bias: bool = False
    ):
        super().__init__()
        assert d_out % n_heads == 0, "d_out must be divisible by n_heads"

        self.d_out = d_out
        self.n_heads = n_heads
        self.d_head = d_out // n_heads

        # Query, Key, Value projection layers
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Output projection
        self.proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        # Register causal mask as buffer (not a parameter)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply multi-head self-attention.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_in)

        Returns:
            Output tensor of shape (batch_size, seq_len, d_out)
        """
        batch_size, seq_len, d_in = x.shape

        # Project to Q, K, V
        query = self.W_query(x)  # (batch_size, seq_len, d_out)
        key = self.W_key(x)      # (batch_size, seq_len, d_out)
        value = self.W_value(x)  # (batch_size, seq_len, d_out)

        # Reshape for multi-head attention
        # (batch_size, seq_len, n_heads, d_head)
        query = query.view(batch_size, seq_len, self.n_heads, self.d_head)
        key = key.view(batch_size, seq_len, self.n_heads, self.d_head)
        value = value.view(batch_size, seq_len, self.n_heads, self.d_head)

        # Transpose to (batch_size, n_heads, seq_len, d_head)
        query = query.permute(0, 2, 1, 3)
        key = key.permute(0, 2, 1, 3)
        value = value.permute(0, 2, 1, 3)

        # Scaled dot-product attention
        # (batch_size, n_heads, seq_len, seq_len)
        attention_scores = torch.matmul(query, key.transpose(-2, -1))

        # Apply causal mask (prevents attending to future tokens)
        attention_scores.masked_fill_(
            self.mask[:seq_len, :seq_len].unsqueeze(0).unsqueeze(0),
            float('-inf')
        )

        # Scale and normalize
        attention_scores = attention_scores / (self.d_head ** 0.5)
        attention_weights = torch.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # Apply attention to values
        # (batch_size, n_heads, seq_len, d_head)
        context = torch.matmul(attention_weights, value)

        # Reshape back to (batch_size, seq_len, d_out)
        context = context.permute(0, 2, 1, 3).contiguous()
        context = context.view(batch_size, seq_len, self.d_out)

        # Final output projection
        output = self.proj(context)

        return output
