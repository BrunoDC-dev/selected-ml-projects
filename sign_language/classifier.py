"""LSA64 classifier from the team notebook."""

import torch
from torch import nn


class SignLanguageHybrid(nn.Module):
    """Classify an isolated sign from a batch of equal-length landmark sequences."""

    def __init__(self, input_size=126, num_classes=64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(input_size, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.rnn = nn.GRU(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )
        self.attention = nn.Linear(128 * 2, 1)
        self.fc = nn.Sequential(
            nn.Linear(128 * 2, 64), nn.ReLU(), nn.Linear(64, num_classes)
        )

    def forward(self, x):
        """Return one vector of 64 logits per clip. Input order is batch, time, coordinates."""
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        output, _ = self.rnn(x)

        # Normalize across time so each clip has a single weighted context.
        attn_weights = torch.softmax(self.attention(output), dim=1)
        context = torch.sum(attn_weights * output, dim=1)
        return self.fc(context)
