"""Team model from the two-output propeller experiment, with a configuration helper."""

import torch
from torch import nn


class PropellerDamageCNN2DWithTime(nn.Module):
    """Fuse spectral and temporal features to estimate blade damage."""

    def __init__(
        self,
        freq_n_bands: int = 10,
        freq_seq_len: int = 11,
        dropout_p: float = 0.2,
        time_in_channels: int = 10,
        time_seq_len: int = 256,
        hidden_sizes: tuple[int, ...] = (64, 32),
        n_outputs: int = 1,
    ):
        super().__init__()
        self.freq_n_bands = freq_n_bands
        self.freq_seq_len = freq_seq_len

        # Spectral branch. The flat feature order is preserved by view().
        self.conv1_f = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.relu1_f = nn.ReLU()
        self.drop1_f = nn.Dropout2d(dropout_p)
        self.conv2_f = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.relu2_f = nn.ReLU()
        self.drop2_f = nn.Dropout2d(dropout_p)
        self.fc_f = nn.Linear(16 * freq_n_bands * freq_seq_len, 64)
        self.relu_f = nn.ReLU()

        # Time branch. Adaptive pooling fixes the width before projection.
        self.conv1_t = nn.Conv1d(time_in_channels, 16, kernel_size=3, padding=1)
        self.relu1_t = nn.ReLU()
        self.drop1_t = nn.Dropout(dropout_p)
        self.conv2_t = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.relu2_t = nn.ReLU()
        self.drop2_t = nn.Dropout(dropout_p)
        self.pool_t = nn.AdaptiveAvgPool1d(16)
        self.fc_t = nn.Linear(32 * 16, 64)
        self.relu_t = nn.ReLU()

        # Two 64-dimensional embeddings meet at the regression head.
        layers = []
        prev = 64 * 2
        for hs in hidden_sizes:
            layers += [nn.Linear(prev, hs), nn.ReLU(), nn.Dropout(dropout_p)]
            prev = hs
        layers.append(nn.Linear(prev, n_outputs))
        self.fc = nn.Sequential(*layers)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Conv1d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x_freq: torch.Tensor, x_time: torch.Tensor) -> torch.Tensor:
        """Read a flat spectral vector per sample and a channels-first time series."""
        f = x_freq.view(-1, 1, self.freq_n_bands, self.freq_seq_len)
        f = self.drop1_f(self.relu1_f(self.conv1_f(f)))
        f = self.drop2_f(self.relu2_f(self.conv2_f(f)))
        f = f.flatten(start_dim=1)
        f = self.relu_f(self.fc_f(f))

        t = self.drop1_t(self.relu1_t(self.conv1_t(x_time)))
        t = self.drop2_t(self.relu2_t(self.conv2_t(t)))
        t = self.pool_t(t).flatten(start_dim=1)
        t = self.relu_t(self.fc_t(t))

        h = torch.cat([f, t], dim=1)
        return self.fc(h)


def damage_model() -> PropellerDamageCNN2DWithTime:
    """Instantiate the configuration used in the two-target study."""
    return PropellerDamageCNN2DWithTime(
        freq_n_bands=16,
        freq_seq_len=10,
        dropout_p=0.2,
        time_in_channels=6,
        time_seq_len=256,
        hidden_sizes=(64, 32, 16, 8),
        n_outputs=2,
    )
