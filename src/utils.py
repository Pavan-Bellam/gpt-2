"""
Utility functions for text generation and tokenization.
"""

import torch
from typing import Any


def generate_text_sample(
    model: torch.nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int
) -> torch.Tensor:
    """
    Generate text autoregressively from a given prompt.

    Uses greedy decoding (selecting the most probable token at each step).

    Args:
        model: The GPT model to use for generation
        idx: Initial token indices of shape (batch_size, seq_len)
        max_new_tokens: Number of new tokens to generate
        context_size: Maximum context length (tokens beyond this are truncated)

    Returns:
        Extended token sequence of shape (batch_size, seq_len + max_new_tokens)
    """
    model.eval()

    for _ in range(max_new_tokens):
        # Crop context to maximum size
        idx_cond = idx[:, -context_size:]

        # Get predictions (no gradient needed)
        with torch.no_grad():
            logits = model(idx_cond)

        # Focus only on last time step
        logits = logits[:, -1, :]  # (batch_size, vocab_size)

        # Convert to probabilities
        probs = torch.softmax(logits, dim=-1)

        # Greedy sampling: select most probable token
        idx_next = torch.argmax(probs, dim=-1, keepdim=True)  # (batch_size, 1)

        # Append to sequence
        idx = torch.cat((idx, idx_next), dim=1)

    return idx


def text_to_token_ids(text: str, tokenizer: Any) -> torch.Tensor:
    """
    Encode text to token indices.

    Args:
        text: Input text string
        tokenizer: Tokenizer instance (e.g., tiktoken encoder)

    Returns:
        Token indices as tensor of shape (1, num_tokens)
    """
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    return torch.tensor(encoded).unsqueeze(0)


def token_ids_to_text(token_ids: torch.Tensor, tokenizer: Any) -> str:
    """
    Decode token indices back to text.

    Args:
        token_ids: Token indices of shape (batch_size, seq_len) or (seq_len,)
        tokenizer: Tokenizer instance (e.g., tiktoken encoder)

    Returns:
        Decoded text string
    """
    # Flatten to 1D if batched
    flat_ids = token_ids.squeeze(0) if token_ids.dim() > 1 else token_ids
    flat_ids = flat_ids.tolist()

    return tokenizer.decode(flat_ids)


def generate_and_print(
    model: torch.nn.Module,
    tokenizer: Any,
    device: torch.device,
    prompt: str,
    max_new_tokens: int = 50
) -> str:
    """
    Generate text from a prompt and return the result.

    Convenience function that combines tokenization, generation, and decoding.

    Args:
        model: The GPT model
        tokenizer: Tokenizer instance
        device: Device to run generation on (cpu/cuda)
        prompt: Text prompt to start generation
        max_new_tokens: Number of tokens to generate (default: 50)

    Returns:
        Generated text including the prompt
    """
    model.eval()

    # Get context size from model
    context_size = model.position_embedding.weight.shape[0]

    # Encode prompt
    encoded = text_to_token_ids(prompt, tokenizer).to(device)

    # Generate
    with torch.no_grad():
        token_ids = generate_text_sample(
            model, encoded, max_new_tokens, context_size
        )

    # Decode and return
    return token_ids_to_text(token_ids, tokenizer)
