"""Measure the largest drop after a simulated fault, then match runs across variants."""

from math import isfinite
from statistics import fmean


def maximum_drop_cm(altitude_m, fault_step, hz=400):
    """Include the fault sample and the sample exactly five seconds later.

    Return None if the window is incomplete. Never count such a run as zero.
    """
    if hz <= 0 or fault_step < 0:
        raise ValueError(
            "Expected a positive sampling rate and a nonnegative fault step"
        )
    end = fault_step + 5 * hz
    if end >= len(altitude_m):
        return None
    window = altitude_m[fault_step : end + 1]
    if not all(isfinite(value) for value in window):
        raise ValueError("Altitude samples must be finite")
    return 100.0 * (window[0] - min(window))


def matched_means(by_variant):
    """Summarize {variant: {(scenario, repeat): drop_in_cm_or_None}}.

    Supply all compared variants before selecting which means to display.
    """
    if not by_variant:
        raise ValueError("Supply at least one variant")
    complete = []
    for rows in by_variant.values():
        valid = set()
        for key, value in rows.items():
            if value is None:
                continue
            if not isfinite(value) or value < 0:
                raise ValueError("Each observed drop must be finite and nonnegative")
            valid.add(key)
        complete.append(valid)
    common = set.intersection(*complete)
    if not common:
        raise ValueError("No shared complete windows")
    means = {
        name: fmean(rows[key] for key in common) for name, rows in by_variant.items()
    }
    return len(common), means
