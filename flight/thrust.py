"""One simulated control step. All four commands are in newtons."""

import numpy as np

MAX_MOTOR_N = 6.0


def conservar_total(mando_ppo, total):
    """Share the requested change equally among motors with remaining capacity."""
    mando = np.asarray(mando_ppo, dtype=float).copy()
    for _ in range(len(mando)):
        diferencia = total - mando.sum()
        if abs(diferencia) < 1e-09:
            break
        if diferencia > 0:
            libres = mando < MAX_MOTOR_N
        else:
            libres = mando > 0
        if not libres.any():
            break
        por_rotor = diferencia / libres.sum()
        mando[libres] = np.clip(mando[libres] + por_rotor, 0.0, MAX_MOTOR_N)
    return mando


def scale_commands(baseline, action):
    """Isolate the experiment's proportional PPO correction, using supplied commands."""
    baseline = np.asarray(baseline, dtype=float)
    if baseline.shape != (4,) or not np.all(np.isfinite(baseline)):
        raise ValueError("Expected four finite baseline commands")
    if np.any((baseline < 0) | (baseline > MAX_MOTOR_N)):
        raise ValueError("Commands must lie in [0, 6]")
    if not -1 <= action <= 1:
        raise ValueError("Expected a bounded PPO action")
    delta = 0.6 * action * baseline / max(1.0, float(baseline.max()))
    return np.clip(baseline + delta, 0, MAX_MOTOR_N)


def extra_request(height_error, vertical_speed_error, action):
    """Shared request in newtons after activation. Errors are measured minus target."""
    if not -1 <= action <= 1:
        raise ValueError("Expected a bounded SAC action")
    deficit = max(0.0, -height_error - 0.45 * vertical_speed_error)
    return min(3.0, max(0.0, 0.826 * deficit + 1.80 * action))
