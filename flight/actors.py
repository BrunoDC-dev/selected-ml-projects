"""Compact deterministic actor paths for inspection, initialized from scratch.

The study trained with Stable-Baselines3. These review adapters omit critics,
exploration distributions, optimization and all trained parameters.
"""

from torch import nn

from .transformer import VentanaTransformer


class CorrectionActor(nn.Module):
    """Convert the last causal state to one clipped PPO action."""

    def __init__(self):
        super().__init__()
        self.features = VentanaTransformer(lecturas=4)
        self.mean = nn.Sequential(
            nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)
        )

    def forward(self, history):
        return self.mean(self.features(history)).clamp(-1, 1)


class AssistanceActor(nn.Module):
    """Return the squashed mean of a separate SAC actor for the extra thrust request."""

    def __init__(self):
        super().__init__()
        self.mean = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh(),
        )

    def forward(self, observation):
        return self.mean(observation)
