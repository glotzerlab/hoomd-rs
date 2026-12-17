# Copyright (c) 2024-2026 The Regents of the University of Michigan.
# Part of hoomd-rs, released under the BSD 3-Clause License.

"""Compute averages and their uncertainties from the logs."""

import polars as pl

from .load import VARIANT_COLUMNS
from .thresholds import K_SIGMA

QUANTITIES = ["pressure", "density", "u", "t_trans", "t_rot"]
"""Quantities averaged over the equilibrated portion of each job."""

JOB_COLUMNS = ["job_id", "replicate", *VARIANT_COLUMNS]


def replicate_means(logs: pl.DataFrame) -> pl.DataFrame:
    """Average each quantity over the equilibrated steps of each job.

    Returns a long frame with one row per (job, quantity).
    """
    return (
        logs.filter(pl.col("equilibrated"))
        .group_by(JOB_COLUMNS)
        .agg(pl.col("group").first(), pl.col(QUANTITIES).mean())
        .unpivot(
            index=[*JOB_COLUMNS, "group"],
            on=QUANTITIES,
            variable_name="quantity",
            value_name="value",
        )
        .drop_nulls("value")
    )


def ensemble_stats(means: pl.DataFrame) -> pl.DataFrame:
    """Combine replicate means into a mean and standard error for each variant.

    A variant is one (group, protocol, mode). ``sem`` is null when there is only one
    replicate.
    """
    return (
        means.group_by(*VARIANT_COLUMNS, "quantity")
        .agg(
            pl.col("group").first(),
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


def kinetic_energy(logs: pl.DataFrame) -> pl.DataFrame:
    """Equilibrated kinetic energies with one row per (step, kind).

    ``kind`` is ``translational`` or ``rotational``.
    """
    equilibrated = logs.filter(pl.col("equilibrated"))
    return pl.concat(
        equilibrated.select(
            *JOB_COLUMNS,
            "group",
            kind=pl.lit(kind),
            energy=pl.col(f"{kind}_kinetic_energy"),
            dof=pl.col(f"{kind}_degrees_of_freedom").cast(pl.Float64),
        )
        for kind in ["translational", "rotational"]
    ).filter(pl.col("energy").is_not_null(), pl.col("dof") > 0)


def kinetic_energy_moments(logs: pl.DataFrame) -> pl.DataFrame:
    """Variance of the kinetic energy of each job, for each kind of degree of freedom.

    Returns one row per (job, kind) with the canonical expectation ``dof * T**2 / 2``.
    """
    return (
        kinetic_energy(logs)
        .group_by(*JOB_COLUMNS, "kind")
        .agg(
            pl.col("group").first(),
            ke_variance=pl.col("energy").var(ddof=1),
            dof=pl.col("dof").first(),
        )
        .with_columns(expected_variance=pl.col("dof") * pl.col("temperature") ** 2 / 2.0)
    )


def drift(logs: pl.DataFrame) -> pl.DataFrame:
    """Fit a line to the total energy per body vs. step of each job.

    Returns one row per job with the slope (energy per body per step), the standard
    deviation of the residuals, and a flag for non-finite energy samples. Jobs with
    non-finite samples are included even when a fit is unavailable.
    """
    step = pl.col("step").cast(pl.Float64)
    energy = pl.col("e_total")
    slope = pl.cov(step, energy) / step.var()
    residual = (energy - energy.mean()) - slope * (step - step.mean())
    return (
        logs.filter(pl.col("equilibrated"), energy.is_not_null())
        .group_by(*JOB_COLUMNS, "has_thermostat_energy")
        .agg(
            pl.col("group").first(),
            slope=slope,
            fluctuation=residual.std(),
            non_finite_energy=(~energy.is_finite()).any(),
        )
        .filter(pl.col("slope").is_not_null() | pl.col("non_finite_energy"))
    )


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
        .group_by(JOB_COLUMNS)
        .agg(
            pl.col("group").first(),
            steps_per_second=pl.col("d_step").sum() / pl.col("d_time").sum(),
        )
    )
