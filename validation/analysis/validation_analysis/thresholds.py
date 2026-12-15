# Copyright (c) 2024-2026 The Regents of the University of Michigan.
# Part of hoomd-rs, released under the BSD 3-Clause License.

"""Tolerances for the validation checks."""

from dataclasses import dataclass

K_SIGMA = 3.0
"""Number of standard errors allowed between a mean and its expected value."""

EQUILIBRATED_AFTER_FRACTION = 0.20
"""Each job is equilibrated after this fraction of its steps. Averages use only the rest."""


@dataclass(frozen=True)
class Thresholds:
    """Fixed tolerances for checks that are not statistical comparisons.

    Energies are per body, and drift is per simulation step.
    """

    max_drift_per_step: float
    max_fluctuation: float


DEFAULT = Thresholds(max_drift_per_step=1e-8, max_fluctuation=1e-3)

BY_MODEL: dict[str, Thresholds] = {
    "lj-fluid": Thresholds(max_drift_per_step=1e-8, max_fluctuation=1e-3),
    "lj-cube-fluid": Thresholds(max_drift_per_step=1e-8, max_fluctuation=1e-3),
}


def get(model: str) -> tuple[Thresholds, bool]:
    """Get the thresholds for a model and whether they are the fallback values."""
    if model in BY_MODEL:
        return BY_MODEL[model], False
    return DEFAULT, True
