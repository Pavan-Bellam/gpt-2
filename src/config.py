"""
Model configuration settings.

This module contains pre-defined configurations for different model sizes.
"""

from typing import Dict, Any, TypedDict


class GPTConfig(TypedDict):
    """Type definition for GPT model configuration."""
    vocab_size: int
    context_length: int
    embed_dim: int
    n_heads: int
    n_layers: int
    dropout: float
    qkv_bias: bool
    stride: int


# GPT-124M configuration (similar to GPT-2 small)
GPT_CONFIG_124M: GPTConfig = {
    "vocab_size": 50257,      # GPT-2 vocabulary size
    "context_length": 128,     # Maximum sequence length
    "embed_dim": 768,          # Embedding dimension
    "n_heads": 12,             # Number of attention heads
    "n_layers": 12,            # Number of transformer blocks
    "dropout": 0.1,            # Dropout probability
    "qkv_bias": True,          # Use bias in attention projections
    "stride": 32               # Stride for data loader (window overlap)
}


def get_config(model_size: str = "124M") -> GPTConfig:
    """
    Get model configuration by size.

    Args:
        model_size: Size of the model ("124M" currently supported)

    Returns:
        Configuration dictionary for the specified model size

    Raises:
        ValueError: If model_size is not recognized
    """
    configs = {
        "124M": GPT_CONFIG_124M,
    }

    if model_size not in configs:
        raise ValueError(
            f"Unknown model size: {model_size}. "
            f"Available sizes: {list(configs.keys())}"
        )

    return configs[model_size]
