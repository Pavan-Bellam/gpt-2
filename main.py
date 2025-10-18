"""
Main entry point for training a GPT model from scratch.

This script demonstrates end-to-end training of a GPT-style language model
on custom text data.
"""

import torch
import tiktoken

from src.data.dataset import create_dataloader
from src.config import GPT_CONFIG_124M
from src.model.gpt_model import GPTModel
from src.visualization import plot_losses
from train import train_model


def main():
    """Main training function."""
    # Set random seed for reproducibility
    torch.manual_seed(42)

    # Configuration
    file_path = 'data/the-verdict.txt'  # Update with your training data path
    cfg = GPT_CONFIG_124M
    train_ratio = 0.9
    batch_size = 2
    num_epochs = 10
    learning_rate = 1e-4
    weight_decay = 0.1

    # Load and split data
    print("Loading training data...")
    with open(file_path, 'r', encoding='utf-8') as f:
        raw_text = f.read()

    split_idx = int(len(raw_text) * train_ratio)
    train_text = raw_text[:split_idx]
    val_text = raw_text[split_idx:]

    print(f"Training characters: {len(train_text):,}")
    print(f"Validation characters: {len(val_text):,}")
    print("-" * 80)

    # Create data loaders
    train_dataloader = create_dataloader(
        train_text,
        batch_size=batch_size,
        max_length=cfg["context_length"],
        stride=cfg["stride"],
        drop_last=True,
        shuffle=True,
        num_workers=0
    )

    val_dataloader = create_dataloader(
        val_text,
        batch_size=batch_size,
        max_length=cfg["context_length"],
        stride=cfg["stride"],
        drop_last=True,
        shuffle=False,
        num_workers=0
    )

    # Initialize model and optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = GPTModel(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    print("-" * 80)

    # Train model
    tokenizer = tiktoken.get_encoding("r50k_base")

    train_losses, val_losses, tokens_seen = train_model(
        model=model,
        train_loader=train_dataloader,
        val_loader=val_dataloader,
        optimizer=optimizer,
        device=device,
        num_epochs=num_epochs,
        eval_freq=5,
        eval_iter=5,
        start_context="Every effort moves you",
        tokenizer=tokenizer
    )

    # Plot training curves
    epochs = torch.linspace(0, num_epochs, len(train_losses))
    plot_losses(epochs, train_losses, val_losses, tokens_seen)


if __name__ == "__main__":
    main()
