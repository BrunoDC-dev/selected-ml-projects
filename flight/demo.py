"""Trace an illustrative decision and compare toy altitude records. Simulation only."""

import numpy as np
import torch

from .actors import AssistanceActor, CorrectionActor
from .alarm import ACTIVAR, CASILLEROS, actualizar_q, casillero, elegir_accion
from .metrics import matched_means, maximum_drop_cm
from .selector import SelectorVentaja, decidir_inicio
from .thrust import conservar_total, extra_request, scale_commands
from .transformer import indices_ventana


def toy_selector():
    """Construct a transparent 16 → 48 → 48 → 1 example with a known trigger.

    Only elapsed time passes through the active path. The hidden weights and
    threshold here are artificial. The experiment learned its own selector.
    """
    first = np.zeros((16, 48), dtype=np.float32)
    first[-1, 0] = 1
    middle = np.eye(48, dtype=np.float32)
    last = np.zeros((48, 1), dtype=np.float32)
    last[0, 0] = 1
    layers = [(first, np.zeros(48)), (middle, np.zeros(48)), (last, np.array([-0.09]))]
    return SelectorVentaja(np.zeros(16), np.ones(16), 1.0, layers)


@torch.no_grad()
def demo():
    torch.manual_seed(23)
    # 81 samples at 400 Hz cover 200 ms, including the current reading.
    history = torch.randn(81, 21)
    window = history[indices_ventana(200, 4)].reshape(1, -1)
    correction = CorrectionActor().eval()(window).item()
    commands = scale_commands([2.2, 1.8, 2.4, 2.0], correction)
    print("Simulation only | Four distinct readings -> 32 features -> one correction")

    # A terminal update is enough to exercise the alarm branch in this fixture.
    table = np.zeros((CASILLEROS, 2))
    state = casillero([0.20, 0.25, 0.65, 2.30])
    actualizar_q(table, state, ACTIVAR, 1.0, None, True, 1.0, 0.99)
    # The fixture supplies a single encoded observation instead of running physics.
    observation = torch.randn(1, 16)
    if elegir_accion(table, state) == ACTIVAR:
        # Times are milliseconds relative to the alarm. In the experiment the
        # corresponding simulation step indices were used for the same ordering.
        opportunities = (
            (ms, np.r_[observation[0, :15].numpy(), ms / 1000])
            for ms in range(0, 301, 20)
        )
        time_ms, trigger = decidir_inicio(
            opportunities, toy_selector(), paso_limite=300
        )
        if trigger:
            assistance = AssistanceActor().eval()(observation).item()
            request = extra_request(-0.45, -0.6, assistance)
            commands = conservar_total(commands, commands.sum() + request)
            print(
                f"Illustrative alarm -> {trigger} at {time_ms} ms -> {len(commands)} bounded commands"
            )

    # A third run ends early and must be excluded from both means.
    complete = maximum_drop_cm([3, 2.6, 2.4, 2.6, 2.8, 3], 0, hz=1)
    partial = maximum_drop_cm([3, 2.9], 0, hz=1)
    n, means = matched_means(
        {
            "A": {1: complete, 2: 40.0, 3: 100.0},
            "B": {1: 45.0, 2: 35.0, 3: partial},
        }
    )
    print(
        f"Synthetic example | {n} matched flights, A {means['A']:.1f} cm, B {means['B']:.1f} cm"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    demo()
