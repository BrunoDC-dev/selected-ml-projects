"""Wrist-relative normalization from the LSA64 dataset class, without file I/O."""

import numpy as np


def normalize_hand(hand_sequence):
    """Translate each frame to its wrist, preserving the original missing-hand rule."""
    wrists = hand_sequence[:, 0:1, :]
    relative = hand_sequence - wrists
    mask = (wrists.sum(axis=2) == 0).reshape(-1, 1, 1)
    relative[mask.repeat(21, axis=1).repeat(3, axis=2)] = 0
    return relative


def paired_hands(left, right):
    """Convert two synchronized [frames, 21, 3] arrays into [frames, 126]."""
    if left.shape != right.shape or left.ndim != 3 or left.shape[1:] != (21, 3):
        raise ValueError("Expect matching hand sequences with shape [frames, 21, 3]")
    left_relative = normalize_hand(left)
    right_relative = normalize_hand(right)
    return np.concatenate(
        [left_relative.reshape(-1, 63), right_relative.reshape(-1, 63)], axis=1
    )
