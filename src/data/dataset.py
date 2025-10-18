"""
Dataset and DataLoader utilities for GPT training.
"""

import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Any


class GPTDataset(Dataset):
    """
    Dataset for GPT-style language modeling.

    Creates sliding window samples from text where each sample consists of
    an input sequence and target sequence (shifted by one token).

    Args:
        text: Raw text string to create dataset from
        tokenizer: Tokenizer instance (e.g., tiktoken encoder)
        max_length: Maximum sequence length for each sample
        stride: Stride for sliding window (controls overlap between samples)

    Attributes:
        input_ids: List of input token sequences
        target_ids: List of target token sequences (inputs shifted by 1)
    """

    def __init__(
        self,
        text: str,
        tokenizer: Any,
        max_length: int,
        stride: int
    ):
        self.input_ids = []
        self.target_ids = []

        # Tokenize the entire text
        token_ids = tokenizer.encode(text)
        print(f"Encoded text with {len(token_ids)} tokens")

        # Create sliding window samples
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1:i + max_length + 1]

            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

        print(f"Created dataset with {len(self.input_ids)} samples")

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample.

        Args:
            idx: Index of the sample

        Returns:
            Tuple of (input_ids, target_ids)
        """
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader(
    text: str,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0
) -> DataLoader:
    """
    Create a DataLoader for GPT training.

    Args:
        text: Raw text string to create dataset from
        batch_size: Number of samples per batch (default: 4)
        max_length: Maximum sequence length (default: 256)
        stride: Stride for sliding window (default: 128)
        shuffle: Whether to shuffle the data (default: True)
        drop_last: Whether to drop the last incomplete batch (default: True)
        num_workers: Number of worker processes for data loading (default: 0)

    Returns:
        DataLoader instance ready for training
    """
    tokenizer = tiktoken.get_encoding("r50k_base")
    dataset = GPTDataset(text, tokenizer, max_length, stride)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )

    return dataloader
