"""
Building LLM from Scratch - A PyTorch GPT implementation.

This package provides a complete implementation of a GPT-style language model
built from scratch for educational purposes.
"""

__version__ = "0.1.0"

from src.config import GPT_CONFIG_124M, get_config
from src.model.gpt_model import GPTModel
from src.utils import (
    generate_text_sample,
    text_to_token_ids,
    token_ids_to_text,
    generate_and_print
)

__all__ = [
    "GPT_CONFIG_124M",
    "get_config",
    "GPTModel",
    "generate_text_sample",
    "text_to_token_ids",
    "token_ids_to_text",
    "generate_and_print",
]
