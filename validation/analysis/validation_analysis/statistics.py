# Copyright (c) 2024-2026 The Regents of the University of Michigan.
# Part of hoomd-rs, released under the BSD 3-Clause License.

"""Compute averages and their uncertainties from the logs."""

import numpy as np
import polars as pl

from .load import GROUP_COLUMNS, VARIANT_COLUMNS
from .thresholds import K_SIGMA

QUANTITIES = ["pressure", "density", "u", "t_trans", "t_rot"]
"""Quantities averaged over the equilibrated portion of each job."""


def replicate_means(logs: pl.DataFrame) -> pl.DataFrame:
    """Average each quantity over the equilibrated steps of each job.

    Returns a long frame with one row per (job, quantity).
    """
    equilibrated = logs.filter(pl.col("equilibrated"))
    id_columns = ["job_id", "replicate", *VARIANT_COLUMNS, *GROUP_COLUMNS]
    return (
        equilibrated.group_by(id_columns)
        .agg(pl.col(QUANTITIES).mean())
        .unpivot(index=id_columns, on=QUANTITIES, variable_name="quantity", value_name="value")
        .drop_nulls("value")
    )


def ensemble_stats(means: pl.DataFrame) -> pl.DataFrame:
    """Combine replicate means into a mean and standard error for each variant.

    A variant is one (group, protocol, mode). ``sem`` is null when there is only one
    replicate.
    """
    return (
        means.group_by(*VARIANT_COLUMNS, *GROUP_COLUMNS, "quantity")
        .agg(
            mean=pl.col("value").mean(),
            sem=pl.col("value").std(ddof=1) / pl.len().sqrt(),
            n_replicates=pl.len(),
        )
        .with_columns(
            lo=pl.col("mean") - K_SIGMA * pl.col("sem"),
            hi=pl.col("mean") + K_SIGMA * pl.col("sem"),
        )
        .sort(*VARIANT_COLUMNS, "quantity")
    )


def pooled(stats: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Inverse-variance weighted mean of each quantity over the variants in ``by``.

    Variants without a standard error are excluded.
    """
    weight = 1.0 / pl.col("sem") ** 2
    return (
        stats.filter(pl.col("sem").is_not_null() & (pl.col("sem") > 0))
        .group_by(*by, "quantity")
        .agg(
            pooled_mean=(weight * pl.col("mean")).sum() / weight.sum(),
            pooled_sem=1.0 / weight.sum().sqrt(),
            n_variants=pl.len(),
        )
    )


def kinetic_energy_moments(logs: pl.DataFrame) -> pl.DataFrame:
    """Mean and variance of the kinetic energy of each job, for each degree of freedom type.

    Returns one row per (job, kind) with the canonical expectations ``dof * T / 2`` and
    ``dof * T**2 / 2`` for the mean and variance.
    """
    equilibrated = logs.filter(pl.col("equilibrated"))
    id_columns = ["job_id", "replicate", *VARIANT_COLUMNS, *GROUP_COLUMNS]
    frames = []
    for kind in ["translational", "rotational"]:
        energy = f"{kind}_kinetic_energy"
        dof = f"{kind}_degrees_of_freedom"
        frames.append(
            equilibrated.filter(pl.col(energy).is_not_null() & (pl.col(dof) > 0))
            .group_by(id_columns)
            .agg(
                ke_mean=pl.col(energy).mean(),
                ke_variance=pl.col(energy).var(ddof=1),
                dof=pl.col(dof).first().cast(pl.Float64),
            )
            .with_columns(kind=pl.lit(kind))
        )
    return pl.concat(frames).with_columns(
        expected_variance=pl.col("dof") * pl.col("temperature") ** 2 / 2.0,
    )


def drift(logs: pl.DataFrame) -> pl.DataFrame:
    """Fit a line to the total energy per body vs. step of each job.

    Returns one row per job with the slope (energy per body per step) and the standard
    deviation of the residuals.
    """
    equilibrated = logs.filter(pl.col("equilibrated") & pl.col("e_total").is_not_null())
    id_columns = [
        "job_id",
        "replicate",
        *VARIANT_COLUMNS,
        *GROUP_COLUMNS,
        "has_thermostat_energy",
    ]
    rows = []
    for key, frame in equilibrated.group_by(id_columns):
        if frame.height < 3:  # noqa: PLR2004
            continue
        step = frame["step"].to_numpy().astype(np.float64)
        energy = frame["e_total"].to_numpy()
        slope, intercept = np.polyfit(step, energy, 1)
        residual = energy - (slope * step + intercept)
        rows.append(
            {
                **dict(zip(id_columns, key, strict=True)),
                "slope": slope,
                "fluctuation": float(np.std(residual, ddof=1)),
            }
        )
    return pl.DataFrame(rows)


def steps_per_second(logs: pl.DataFrame) -> pl.DataFrame:
    """Simulation rate of each job, from the logged wall time.

    Wall time restarts with each log segment, so use the sum of positive increments.
    """
    return (
        logs.sort("job_id", "step")
        .with_columns(
            d_step=pl.col("step").diff().over("job_id").cast(pl.Float64),
            d_time=pl.col("wall_time").diff().over("job_id"),
        )
        .filter(pl.col("d_time") > 0)
        .group_by("job_id", "replicate", *VARIANT_COLUMNS, *GROUP_COLUMNS)
        .agg(steps_per_second=pl.col("d_step").sum() / pl.col("d_time").sum())
    )
