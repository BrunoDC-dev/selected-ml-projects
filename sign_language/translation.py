"""Independent executable illustration of the reported LSA-T architecture.

This is a new example based on the architecture description. The exact pose
stem, dropout and vocabulary here are demonstration choices. The study also
examined a separate transfer variant. See the project README.
"""

import math

import torch
from torch import nn


def add_position(sequence):
    """Add sinusoidal positions independently to the visual and text sequences."""
    length, width = sequence.shape[-2:]
    pos = torch.arange(length, device=sequence.device, dtype=sequence.dtype)[:, None]
    exponents = torch.arange(0, width, 2, device=sequence.device, dtype=sequence.dtype)
    angles = pos * torch.exp(-math.log(10000.0) * exponents / width)
    return sequence + torch.stack((angles.sin(), angles.cos()), -1).flatten(-2)


class SentenceModel(nn.Module):
    """Translate equal-length clips and unpadded token prefixes into log probabilities."""

    def __init__(self, vocabulary_size: int):
        super().__init__()
        self.project = nn.Conv1d(1086, 256, 1)
        self.residual = nn.Sequential(
            nn.Conv1d(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(256, 256, 3, padding=1),
        )
        self.tokens = nn.Embedding(vocabulary_size, 256)
        self.transformer = nn.Transformer(
            d_model=256,
            nhead=8,
            num_encoder_layers=2,
            num_decoder_layers=6,
            dim_feedforward=1024,
            dropout=0.0,
            batch_first=True,
        )
        self.readout = nn.Linear(256, vocabulary_size)

    def forward(self, poses, prefix):
        """Read [batch, frames, 1086] and [batch, tokens]. Never expose future tokens."""
        projected = self.project(poses.transpose(1, 2))
        vision = add_position((projected + self.residual(projected)).transpose(1, 2))
        text = add_position(self.tokens(prefix))
        length = prefix.shape[1]
        future = torch.ones(
            length, length, dtype=torch.bool, device=prefix.device
        ).triu(1)
        decoded = self.transformer(vision, text, tgt_mask=future)
        return self.readout(decoded).log_softmax(dim=-1)
