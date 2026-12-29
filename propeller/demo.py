"""Exercise both branches and the training loop with generated windows only."""

import numpy as np
import torch

from .model import damage_model
from .train import train_model_double_cnn


def paired_views(cuts_mm: torch.Tensor, seed: int = 7):
    """Make ten toy signals per example and two synchronized views of one window.

    The toy signals encode arbitrary patterns for a wiring check. They are not
    a physical model of blade damage or a replacement for the flight pipeline.
    """
    generator = torch.Generator().manual_seed(seed)
    t = torch.arange(256) / 256
    total = cuts_mm.sum(dim=1)
    imbalance = (cuts_mm[:, 0] - cuts_mm[:, 1]).abs()
    targets = torch.stack((total, imbalance), dim=1)
    cycles = torch.arange(1, 11)[None, :, None] * 3 + total[:, None, None] / 10
    wave = torch.sin(2 * torch.pi * cycles * t)
    wave += (imbalance[:, None, None] / 20) * torch.cos(2 * torch.pi * 43 * t)
    wave += 0.02 * torch.randn(wave.shape, generator=generator)

    # One window, 16 bands per channel. Keep the 160 entries in flat order.
    spectrum = torch.fft.rfft(wave * torch.hann_window(256), norm="ortho")
    power = spectrum[..., :-1].abs().square()
    spectral = power.reshape(len(wave), 10, 16, 8).sum(-1).flatten(1)
    temporal = wave[:, :6, :].contiguous()
    return spectral, temporal, targets


def demo():
    torch.manual_seed(7)
    cuts = torch.tensor(
        [[10, 10], [20, 0], [0, 20], [0, 0], [5, 5], [8, 2]], dtype=torch.float32
    )
    spectral, temporal, targets = paired_views(cuts)
    model = damage_model().eval()
    with torch.no_grad():
        estimates = model(spectral, temporal)
    print(
        "Two cuts with equal total loss:",
        targets[:2].tolist(),
        "(total, imbalance) in mm",
    )
    print(
        f"Spectral {tuple(spectral.shape)} + time {tuple(temporal.shape)} -> {tuple(estimates.shape)}"
    )
    print("One synthetic training epoch. The loss is a smoke test only.")
    x, t, y = (v.numpy() for v in (spectral, temporal, targets))
    _, history = train_model_double_cnn(
        train_frec=x[:4],
        train_time=t[:4],
        y_train_frec=y[:4],
        y_train_time=y[:4],
        val_frec=x[4:],
        val_time=t[4:],
        y_val_frec=y[4:],
        y_val_time=y[4:],
        freq_n_bands=16,
        freq_seq_len=10,
        hidden_sizes=(64, 32, 16, 8),
        epochs=1,
        batch_size=4,
        early_stopping=True,
        device="cpu",
    )
    if not np.isfinite(history["val_loss"]).all():
        raise ArithmeticError("Non-finite validation loss")


if __name__ == "__main__":
    torch.set_num_threads(1)
    demo()
