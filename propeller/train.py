"""Training loop from the study. Inputs have already been aligned and split."""

import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .model import PropellerDamageCNN2DWithTime


def train_model_double_cnn(
    train_frec: np.ndarray,
    train_time: np.ndarray,
    y_train_frec: np.ndarray,
    y_train_time: np.ndarray,
    val_frec: np.ndarray,
    val_time: np.ndarray,
    y_val_frec: np.ndarray,
    y_val_time: np.ndarray,
    freq_n_bands: int,
    freq_seq_len: int,
    optimizer_name: str = "adam",
    lr: float = 0.001,
    batch_size: int = 32,
    epochs: int = 20,
    hidden_sizes: tuple[int, ...] = (64, 32),
    early_stopping: bool = False,
    patience: int = 5,
    min_delta: float = 0.0001,
    device: str | None = None,
) -> tuple[nn.Module, dict]:
    """Fit aligned time and frequency batches. Each label array uses the same row order."""
    if optimizer_name.lower() not in {"adam", "adadelta"}:
        raise ValueError("Choose Adam or Adadelta")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    train_frec = np.asarray(train_frec, dtype=np.float32)
    train_time = np.asarray(train_time, dtype=np.float32)
    val_frec = np.asarray(val_frec, dtype=np.float32)
    val_time = np.asarray(val_time, dtype=np.float32)

    y_tf = np.asarray(y_train_frec, dtype=np.float32)
    y_tt = np.asarray(y_train_time, dtype=np.float32)
    if not np.array_equal(y_tf, y_tt):
        raise ValueError("Training labels differ between views")
    y_train = y_tf.reshape(-1, 1) if y_tf.ndim == 1 else y_tf
    n_outputs = y_train.shape[1]
    y_vf = np.asarray(y_val_frec, dtype=np.float32)
    y_vt = np.asarray(y_val_time, dtype=np.float32)
    if not np.array_equal(y_vf, y_vt):
        raise ValueError("Validation labels differ between views")
    y_val = y_vf.reshape(-1, 1) if y_vf.ndim == 1 else y_vf

    # Prevent silent broadcasting or a reshape that crosses sample boundaries.
    for frequency, time, targets in (
        (train_frec, train_time, y_train),
        (val_frec, val_time, y_val),
    ):
        count = len(targets)
        if count == 0 or len(frequency) != count or len(time) != count:
            raise ValueError(
                "Both views must have one row per target and a nonempty split"
            )
        if targets.shape != (count, n_outputs):
            raise ValueError("Training and validation targets must have the same width")
        if frequency.size != count * freq_n_bands * freq_seq_len:
            raise ValueError("Spectral width does not match the configured grid")
        if time.ndim != 3 or time.shape[1:] != train_time.shape[1:]:
            raise ValueError(
                "Expect matching time views with dimensions batch, channels, samples"
            )

    train_ds = TensorDataset(
        torch.from_numpy(train_frec),
        torch.from_numpy(train_time),
        torch.from_numpy(y_train),
    )
    val_ds = TensorDataset(
        torch.from_numpy(val_frec), torch.from_numpy(val_time), torch.from_numpy(y_val)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    C_time, L_time = (train_time.shape[1], train_time.shape[2])
    model = PropellerDamageCNN2DWithTime(
        freq_n_bands=freq_n_bands,
        freq_seq_len=freq_seq_len,
        dropout_p=0.2,
        time_in_channels=C_time,
        time_seq_len=L_time,
        hidden_sizes=hidden_sizes,
        n_outputs=n_outputs,
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = (
        torch.optim.Adam(model.parameters(), lr=lr)
        if optimizer_name.lower() == "adam"
        else torch.optim.Adadelta(model.parameters(), lr=lr)
    )

    best_val = float("inf")
    best_wts = copy.deepcopy(model.state_dict())
    no_improve = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        run_loss = 0.0
        for xf, xt, y in train_loader:
            xf, xt, y = (xf.to(device), xt.to(device), y.to(device))
            optimizer.zero_grad()
            preds = model(xf, xt)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * xf.size(0)
        train_loss = run_loss / len(train_loader.dataset)

        model.eval()
        run_loss = 0.0
        with torch.no_grad():
            for xf, xt, y in val_loader:
                xf, xt, y = (xf.to(device), xt.to(device), y.to(device))
                preds = model(xf, xt)
                run_loss += criterion(preds, y).item() * xf.size(0)
        val_loss = run_loss / len(val_loader.dataset)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(
            f"Epoch {epoch}/{epochs} — train_loss: {train_loss:.4f}, val_loss: {val_loss:.4f}"
        )
        if early_stopping:
            if val_loss + min_delta < best_val:
                best_val = val_loss
                best_wts = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(
                        f"Early stop at epoch {epoch}. Best validation loss: {best_val:.4f}"
                    )
                    break
    if early_stopping:
        model.load_state_dict(best_wts)
    return (model, history)
