"""
Training utilities and main training loop for GPT model.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Tuple, List, Any

from src.data.dataset import create_dataloader
from src.config import GPT_CONFIG_124M
from src.utils import generate_text_sample, text_to_token_ids, token_ids_to_text
from src.model.gpt_model import GPTModel


def calc_loss_batch(
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    model: nn.Module,
    device: torch.device
) -> torch.Tensor:
    """
    Calculate loss for a single batch.

    Args:
        input_batch: Input token indices (batch_size, seq_len)
        target_batch: Target token indices (batch_size, seq_len)
        model: GPT model
        device: Device to run computation on

    Returns:
        Scalar loss tensor
    """
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    logits = model(input_batch)

    # Flatten logits and targets for cross-entropy
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1),
        target_batch.flatten()
    )

    return loss


def calc_loss_loader(
    data_loader: DataLoader,
    model: nn.Module,
    device: torch.device,
    num_batches: int = None
) -> float:
    """
    Calculate average loss over a data loader.

    Args:
        data_loader: DataLoader to evaluate
        model: GPT model
        device: Device to run computation on
        num_batches: Limit evaluation to this many batches (default: None, use all)

    Returns:
        Average loss over the data loader
    """
    total_loss = 0.0

    if len(data_loader) == 0:
        return float("nan")

    num_batches = num_batches or len(data_loader)
    num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break

        loss = calc_loss_batch(input_batch, target_batch, model, device)
        total_loss += loss.item()

    return total_loss / num_batches


def evaluate_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    eval_iter: int
) -> Tuple[float, float]:
    """
    Evaluate model on train and validation sets.

    Args:
        model: GPT model to evaluate
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Device to run computation on
        eval_iter: Number of batches to evaluate on

    Returns:
        Tuple of (train_loss, val_loss)
    """
    model.eval()

    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, eval_iter)

    model.train()

    return train_loss, val_loss


def generate_and_print_sample(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    start_context: str
) -> None:
    """
    Generate and print a text sample during training.

    Args:
        model: GPT model
        tokenizer: Tokenizer instance
        device: Device to run generation on
        start_context: Starting text prompt
    """
    model.eval()

    # Get context size from model
    context_size = model.position_embedding.weight.shape[0]

    # Encode starting context
    encoded = text_to_token_ids(start_context, tokenizer).to(device)

    # Generate text
    with torch.no_grad():
        token_ids = generate_text_sample(
            model,
            encoded,
            max_new_tokens=100,
            context_size=context_size
        )

    # Decode and print
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(f"\nGenerated Sample:\n{decoded_text}\n")
    print("-" * 80)

    model.train()


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
    start_context: str,
    tokenizer: Any
) -> Tuple[List[float], List[float], List[int]]:
    """
    Main training loop for GPT model.

    Args:
        model: GPT model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        optimizer: Optimizer instance
        device: Device to run training on
        num_epochs: Number of training epochs
        eval_freq: Evaluate model every N steps
        eval_iter: Number of batches to use for evaluation
        start_context: Text prompt for generating samples
        tokenizer: Tokenizer instance

    Returns:
        Tuple of (train_losses, val_losses, tokens_seen)
    """
    train_losses, val_losses, tokens_seen = [], [], []
    global_step = 0
    total_tokens = 0

    print(f"Training for {num_epochs} epochs...")
    print(f"Device: {device}")
    print("-" * 80)

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()

            # Forward pass and loss calculation
            loss = calc_loss_batch(input_batch, target_batch, model, device)

            # Backward pass
            loss.backward()
            optimizer.step()

            # Track tokens processed
            total_tokens += input_batch.numel()

            # Periodic evaluation
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )

                train_losses.append(train_loss)
                val_losses.append(val_loss)
                tokens_seen.append(total_tokens)

                print(
                    f"Epoch {epoch + 1}/{num_epochs} | "
                    f"Step {global_step} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {val_loss:.4f}"
                )

            global_step += 1

        # Generate sample at end of each epoch
        generate_and_print_sample(model, tokenizer, device, start_context)

    print("Training completed!")
    return train_losses, val_losses, tokens_seen
