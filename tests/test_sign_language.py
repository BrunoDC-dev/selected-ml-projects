"""Check invariance, attention and the boundary between classification and translation."""

import unittest

import numpy as np
import torch

from sign_language.classifier import SignLanguageHybrid
from sign_language.landmarks import paired_hands
from sign_language.translation import SentenceModel


class SignTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)

    def test_wrist_reference_is_invariant_to_translation(self):
        hand = np.random.default_rng(2).random((4, 21, 3))
        centered = paired_hands(hand, hand)
        self.assertEqual(centered.shape, (4, 126))
        np.testing.assert_allclose(
            paired_hands(hand + 3, hand - 2), centered, atol=1e-12
        )

    def test_missing_wrist_zeroes_only_one_hand(self):
        hand = np.random.default_rng(8).random((4, 21, 3))
        missing = hand.copy()
        missing[1, 0] = 0
        out = paired_hands(missing, hand)
        self.assertFalse(out[1, :63].any())
        self.assertTrue(out[1, 63:].any())

    def test_attention_pools_the_time_axis(self):
        model = SignLanguageHybrid().eval()
        x = torch.randn(2, 30, 126)
        features = model.cnn(x.transpose(1, 2)).transpose(1, 2)
        states, _ = model.rnn(features)
        weights = model.attention(states).softmax(dim=1)
        self.assertEqual(weights.shape, (2, 15, 1))
        torch.testing.assert_close(weights.sum(1), torch.ones(2, 1))
        expected = model.fc((weights * states).sum(dim=1))
        self.assertEqual(expected.shape, (2, 64))
        torch.testing.assert_close(model(x), expected)

    @torch.no_grad()
    def test_decoder_cannot_use_future_tokens(self):
        translator = SentenceModel(32).eval()
        poses = torch.randn(1, 8, 1086)
        before = translator(poses, torch.tensor([[1, 3, 7, 8]]))
        after = translator(poses, torch.tensor([[1, 3, 19, 23]]))
        self.assertEqual(before.shape, (1, 4, 32))
        torch.testing.assert_close(before.exp().sum(-1), torch.ones(1, 4))
        torch.testing.assert_close(before[:, :2], after[:, :2])
        self.assertFalse(torch.allclose(before[:, 2:], after[:, 2:]))
