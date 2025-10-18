"""
GPT (Generative Pre-trained Transformer) model implementation.
"""

import torch
import torch.nn as nn
from typing import Dict, Any

from src.model.transformer_block import TransformerBlock
from src.model.layers import LayerNorm


class GPTModel(nn.Module):
    """
    GPT-style autoregressive language model.

    Architecture:
        Token Embedding + Positional Embedding
        -> Dropout
        -> N x Transformer Blocks
        -> LayerNorm
        -> Linear (to vocabulary)

    The model uses learned positional embeddings and stacked transformer
    blocks to generate text autoregressively (predicting next token).

    Args:
        cfg: Configuration dictionary containing:
            - vocab_size: Size of the vocabulary
            - context_length: Maximum sequence length
            - embed_dim: Embedding dimension
            - n_layers: Number of transformer blocks
            - n_heads: Number of attention heads per block
            - dropout: Dropout probability
            - qkv_bias: Whether to use bias in attention projections

    Attributes:
        token_embedding: Embeds token indices to vectors
        position_embedding: Embeds position indices to vectors
        transformer_blocks: Stack of N transformer blocks
        final_layer_norm: Final layer normalization before output
        head: Linear layer projecting to vocabulary logits
    """

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()

        # Token and position embeddings
        self.token_embedding = nn.Embedding(cfg["vocab_size"], cfg["embed_dim"])
        self.position_embedding = nn.Embedding(cfg["context_length"], cfg["embed_dim"])

        # Dropout
        self.dropout = nn.Dropout(cfg["dropout"])

        # Stack of transformer blocks
        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        # Final layer normalization
        self.final_layer_norm = LayerNorm(cfg["embed_dim"])

        # Output projection to vocabulary
        self.head = nn.Linear(cfg["embed_dim"], cfg["vocab_size"], bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the GPT model.

        Args:
            x: Input token indices of shape (batch_size, seq_len)

        Returns:
            Logits over vocabulary of shape (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_len = x.shape

        # Generate embeddings
        token_embeds = self.token_embedding(x)  # (batch_size, seq_len, embed_dim)
        pos_embeds = self.position_embedding(
            torch.arange(seq_len, device=x.device)
        )  # (seq_len, embed_dim)

        # Combine embeddings
        x = token_embeds + pos_embeds  # Broadcasting handles batch dimension
        x = self.dropout(x)

        # Apply transformer blocks
        x = self.transformer_blocks(x)

        # Final layer norm and projection to vocabulary
        x = self.final_layer_norm(x)
        logits = self.head(x)  # (batch_size, seq_len, vocab_size)

        return logits
