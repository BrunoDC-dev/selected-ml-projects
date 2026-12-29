"""Inspect two tasks with different inputs, outputs and evaluation criteria."""

import numpy as np
import torch

from .classifier import SignLanguageHybrid
from .landmarks import paired_hands
from .translation import SentenceModel


@torch.no_grad()
def demo():
    torch.manual_seed(19)
    rng = np.random.default_rng(19)
    left, right = rng.random((2, 32, 21, 3), dtype=np.float32)
    clip = torch.from_numpy(paired_hands(left, right)).unsqueeze(0)
    isolated = SignLanguageHybrid().eval()
    logits = isolated(clip)
    print(f"LSA64 | {tuple(clip.shape)} -> {tuple(logits.shape)}   one score per sign")

    # Four arbitrary token IDs in a made-up vocabulary. No original clips or text.
    poses = torch.randn(1, 16, 1086)
    prefix = torch.tensor([[1, 7, 9, 3]])
    translation = SentenceModel(vocabulary_size=32).eval()
    log_probs = translation(poses, prefix)
    print(
        f"LSA-T | {tuple(poses.shape)} + {prefix.size(1)} tokens -> {tuple(log_probs.shape)}   scores by position"
    )
    print(
        "Random weights in both models. This run measures neither accuracy nor translation quality."
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    demo()
