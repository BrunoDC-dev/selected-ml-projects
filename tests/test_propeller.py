"""The two sensor views must agree on the target and contribute to the estimate."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from math import isfinite

import torch

from propeller.demo import paired_views
from propeller.model import damage_model
from propeller.train import train_model_double_cnn


class PropellerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.f, self.t, self.y = paired_views(
            torch.tensor([[10, 10], [20, 0], [0, 20]])
        )

    def test_loss_and_imbalance_have_different_symmetries(self):
        self.assertEqual(self.y.tolist(), [[20, 0], [20, 20], [20, 20]])

    def test_flat_and_grid_spectral_inputs_agree(self):
        model = damage_model().eval()
        flat = model(self.f, self.t)
        self.assertEqual(flat.shape, (3, 2))
        torch.testing.assert_close(model(self.f.view(3, 16, 10), self.t), flat)

    def test_gradients_reach_both_branches(self):
        model = damage_model().eval()
        output = model(self.f, self.t)
        (output - self.y).square().mean().backward()
        for branch in (model.conv1_f, model.conv1_t):
            gradient = branch.weight.grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)

    def test_misaligned_training_and_validation_labels_raise(self):
        f, t, y = (v.numpy() for v in (self.f, self.t, self.y))
        with self.assertRaisesRegex(ValueError, "Training labels"):
            train_model_double_cnn(f, t, y, y[::-1], f, t, y, y, 16, 10, device="cpu")
        with self.assertRaisesRegex(ValueError, "Validation labels"):
            train_model_double_cnn(f, t, y, y, f, t, y, y[::-1], 16, 10, device="cpu")

    def test_rejects_wrong_target_width_before_loss_can_broadcast(self):
        f, t, y = (v.numpy() for v in (self.f, self.t, self.y))
        with self.assertRaisesRegex(ValueError, "same width"):
            train_model_double_cnn(
                f, t, y, y, f, t, y[:, 0], y[:, 0], 16, 10, device="cpu"
            )

    def test_one_epoch_returns_two_outputs_and_finite_losses(self):
        f, t, y = (v.numpy() for v in (self.f, self.t, self.y))
        with redirect_stdout(StringIO()):
            model, history = train_model_double_cnn(
                f[:2],
                t[:2],
                y[:2],
                y[:2],
                f[2:],
                t[2:],
                y[2:],
                y[2:],
                16,
                10,
                epochs=1,
                early_stopping=True,
                device="cpu",
                hidden_sizes=(64, 32, 16, 8),
            )
        self.assertEqual(model(self.f, self.t).shape, (3, 2))
        for metric in ("train_loss", "val_loss"):
            self.assertEqual(len(history[metric]), 1)
            self.assertTrue(isfinite(history[metric][0]))
