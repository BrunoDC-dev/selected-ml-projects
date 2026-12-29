"""Activation logic from the study. The selector runs after an alarm."""

from math import isfinite

import numpy as np


def _predecir(estados, capas):
    """Linear layers with ReLU in the hidden layers and a scalar output."""
    for pesos, sesgo in capas[:-1]:
        lineal = estados @ pesos + sesgo
        estados = np.maximum(lineal, 0)
    pesos, sesgo = capas[-1]
    salida = estados @ pesos + sesgo
    return salida[..., 0]


class SelectorVentaja:
    """Standardize the observation and score activating now versus waiting."""

    def __init__(self, media, desvio, escala, capas):
        self.media = media
        self.desvio = desvio
        self.escala = escala
        self.capas = capas

    def __call__(self, observacion):
        media = self.media
        estado = np.asarray(observacion, dtype=np.float32)
        if estado.shape != media.shape:
            raise ValueError(
                f"Observation has shape {estado.shape} but expected {media.shape}"
            )
        normalizado = (estado - media) / self.desvio
        estado = normalizado.astype(np.float32)
        ventaja = float(_predecir(estado, self.capas))
        return ventaja * self.escala


def decidir_inicio(pasos, selector, margen=0.0, paso_limite=None):
    """Return the first eligible step and trigger. A timeout still requires a live step."""
    for paso, obs in pasos:
        ventaja = float(selector(obs))
        if not isfinite(ventaja):
            raise ValueError("The selector returned a nonfinite advantage")
        if ventaja > margen:
            return (paso, "selector")
        if paso_limite is not None and paso >= paso_limite:
            return (paso, "timeout")
    return (-1, None)
