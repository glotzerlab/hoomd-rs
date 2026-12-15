# Copyright (c) 2024-2026 The Regents of the University of Michigan.
# Part of hoomd-rs, released under the BSD 3-Clause License.

"""Tolerances for the validation checks."""

K_SIGMA = 3.0
"""Number of standard errors allowed between a mean and its expected value."""

EQUILIBRATED_AFTER_FRACTION = 0.20
"""Each job is equilibrated after this fraction of its steps. Averages use only the rest."""

DEFAULT = {"max_drift_per_step": 1e-8, "max_fluctuation": 1e-3}
"""Energy conservation limits, in energy per body (per simulation step for the drift)."""

BY_MODEL: dict[str, dict[str, float]] = {}
"""Models whose energy conservation limits differ from ``DEFAULT``."""
