"""Temporal extractor from the PPO experiment. The wrapper only depends on PyTorch."""

import math

import numpy as np
import torch
from torch import nn

CANALES = 21
CASILLAS = 8


def indices_ventana(ms, n):
    """Negative indices over a 400 Hz history. Repeat each reading to fill eight slots."""
    if n not in (1, 2, 4, 8):
        raise ValueError((ms, n))
    sin_ventana = ms == 0
    una_lectura = n == 1
    if sin_ventana != una_lectura:
        raise ValueError((ms, n))
    lecturas_atras = np.linspace(ms * 0.4, 0, n)
    posiciones = np.rint(lecturas_atras).astype(int)
    indices = -posiciones - 1
    return np.repeat(indices, CASILLAS // n)


class VentanaTransformer(nn.Module):
    """A causal encoder over distinct readings in an eight-slot observation."""

    def __init__(self, lecturas=4):
        super().__init__()
        self.features_dim = 32
        if lecturas not in (2, 4, 8):
            raise ValueError("Use 2, 4 or 8 distinct readings.")
        self.salto = CASILLAS // lecturas
        self.entrada = nn.Linear(CANALES, self.features_dim)
        self.bloque = nn.TransformerEncoderLayer(
            d_model=self.features_dim,
            nhead=2,
            dim_feedforward=56,
            dropout=0.0,
            activation=torch.tanh,
            batch_first=True,
        )

        # Use the original spacing, even when readings are repeated in the input.
        posiciones = torch.linspace(0, CASILLAS - 1, lecturas).unsqueeze(1)
        exponentes = (
            -math.log(10000.0)
            * torch.arange(0, self.features_dim, 2)
            / self.features_dim
        )
        frecuencias = torch.exp(exponentes)
        codificacion = torch.empty(lecturas, self.features_dim)
        codificacion[:, 0::2] = torch.sin(posiciones * frecuencias)
        codificacion[:, 1::2] = torch.cos(posiciones * frecuencias)
        self.register_buffer("posiciones", codificacion)

        # A true entry blocks a query from reading a later observation.
        unos = torch.ones(lecturas, lecturas, dtype=torch.bool)
        self.register_buffer("mascara", unos.triu(1))

    def forward(self, observaciones):
        """Accept a batch of flattened histories. Return the last causal state."""
        todas = observaciones.reshape(-1, CASILLAS, CANALES)
        ventana = todas[:, :: self.salto]
        secuencia = self.entrada(ventana) + self.posiciones
        salida = self.bloque(secuencia, src_mask=self.mascara)
        return salida[:, -1]
