# Copyright (c) 2024-2026 The Regents of the University of Michigan.
# Part of hoomd-rs, released under the BSD 3-Clause License.

"""Pass/fail validation checks."""

import polars as pl

from . import thresholds
from .load import GROUP_COLUMNS, VARIANT_COLUMNS
from .references import KEY_COLUMNS
from .thresholds import K_SIGMA

COLUMNS = [
    "status",
    "check",
    *GROUP_COLUMNS,
    "group",
    "protocol",
    "mode",
    "quantity",
    "value",
    "sem",
    "expected",
    "reference_sem",
    "tolerance",
    "note",
]
STATUS_ORDER = ["fail", "warn", "pass"]

protocol = pl.col("protocol")
is_nvt = protocol.str.starts_with("nvt-")
is_nvt_md = protocol.str.starts_with("nvt-md-")


def _within_k_sigma(expected_sem: pl.Expr | float = 0.0) -> dict[str, pl.Expr]:
    """Compare ``value`` to ``expected`` within ``K_SIGMA`` combined standard errors."""
    tolerance = K_SIGMA * (pl.col("sem") ** 2 + expected_sem**2).sqrt()
    status = (
        pl.when(tolerance.is_nan() | tolerance.is_null())
        .then(pl.lit("warn"))
        .when((pl.col("value") - pl.col("expected")).abs() <= tolerance)
        .then(pl.lit("pass"))
        .otherwise(pl.lit("fail"))
    )
    return {"tolerance": tolerance.fill_nan(None), "status": status}


def _result(frame: pl.DataFrame, check: str, **columns: pl.Expr) -> pl.DataFrame:
    """Select the result columns, filling any that the check does not set with null."""
    frame = frame.with_columns(check=pl.lit(check), **columns)
    return frame.select(
        pl.col(column) if column in frame.columns else pl.lit(None).alias(column)
        for column in COLUMNS
    )


def completeness(jobs: pl.DataFrame) -> pl.DataFrame:
    """Warn about variants whose jobs have not all completed."""
    variants = jobs.group_by(VARIANT_COLUMNS).agg(
        pl.col("group").first(),
        expected=pl.len().cast(pl.Float64),
        value=(pl.col("status") == "complete").sum().cast(pl.Float64),
        running=(pl.col("status") == "running").sum(),
        not_started=(pl.col("status") == "not-started").sum(),
        unreadable_logs=pl.col("unreadable_logs").sum(),
    )
    note = pl.format(
        "{}/{} complete, {} running, {} not started",
        pl.col("value").cast(pl.Int64),
        pl.col("expected").cast(pl.Int64),
        "running",
        "not_started",
    )
    unreadable = pl.format(", {} log segments still being written", "unreadable_logs")
    return _result(
        variants,
        "completeness",
        status=pl.when(pl.col("value") == pl.col("expected"))
        .then(pl.lit("pass"))
        .otherwise(pl.lit("warn")),
        note=pl.when(pl.col("unreadable_logs") > 0)
        .then(pl.concat_str(note, unreadable))
        .otherwise(note),
    )


def _ensemble(stats: pl.DataFrame, quantity: str, protocols: pl.Expr) -> pl.DataFrame:
    return stats.filter(pl.col("quantity") == quantity, protocols).rename({"mean": "value"})


def versus_calibration(
    stats: pl.DataFrame, calibration: pl.DataFrame, quantity: str, protocols: pl.Expr
) -> pl.DataFrame:
    """Compare pressure or density to an independent calibration of the state point."""
    selected = (
        _ensemble(stats, quantity, protocols)
        .join(calibration, on=KEY_COLUMNS, how="left")
        .with_columns(expected=pl.coalesce("reference_mean", f"{quantity}_set"))
    )
    source = (
        pl.when(pl.col("reference_sem").is_null())
        .then(pl.lit("reference uncertainty unavailable"))
        .otherwise(pl.format("reference: {}", "source"))
    )
    return _result(
        selected,
        f"{quantity}-vs-reference",
        **_within_k_sigma(pl.col("reference_sem")),
        note=pl.format("{} replicates; {}", "n_replicates", source),
    )


def kinetic_temperature(stats: pl.DataFrame) -> pl.DataFrame:
    """Compare each kinetic temperature to its thermostat set point."""
    selected = (
        stats.filter(pl.col("quantity").is_in(["t_trans", "t_rot"]), is_nvt_md)
        .rename({"mean": "value"})
        .with_columns(expected=pl.col("temperature"))
    )
    return _result(
        selected,
        "kinetic-temperature",
        **_within_k_sigma(),
        note=pl.format("{} replicates", "n_replicates"),
    )


def consistency(stats: pl.DataFrame, check: str, quantity: str, protocols: pl.Expr) -> pl.DataFrame:
    """Compare each variant to the inverse-variance weighted mean of the others in its group."""
    selected = _ensemble(stats, quantity, protocols).filter(pl.len().over(GROUP_COLUMNS) > 1)
    # Variants without a standard error do not contribute to the pooled mean.
    weight = pl.when(pl.col("sem") > 0).then(1.0 / pl.col("sem") ** 2).otherwise(0.0)
    weighted_value = (weight * pl.col("value")).fill_null(0.0)
    others_weight = weight.sum().over(GROUP_COLUMNS) - weight
    others_mean = (weighted_value.sum().over(GROUP_COLUMNS) - weighted_value) / others_weight
    has_others = others_weight > 0
    selected = selected.with_columns(
        expected=pl.when(has_others).then(others_mean),
        expected_sem=pl.when(has_others).then(1.0 / others_weight.sqrt()),
    )
    return _result(
        selected,
        check,
        **_within_k_sigma(pl.col("expected_sem")),
        note=pl.lit("expected: pooled mean of the other variants"),
    )


def serial_vs_parallel(stats: pl.DataFrame) -> pl.DataFrame:
    """Compare serial and parallel executions of each protocol."""
    # NVE does not sample the state point temperature, and density is fixed in NVT.
    selected = stats.filter(
        protocol != "nve-md",
        (pl.col("quantity") != "density") | ~is_nvt,
    )
    join_columns = [*GROUP_COLUMNS, "protocol", "quantity"]
    serial = selected.filter(pl.col("mode") == "serial").select(
        *join_columns, expected="mean", expected_sem="sem"
    )
    parallel = selected.filter(pl.col("mode") == "parallel").rename({"mean": "value"})
    joined = parallel.join(serial, on=join_columns)
    return _result(
        joined,
        "serial-vs-parallel",
        **_within_k_sigma(pl.col("expected_sem")),
        mode=pl.lit("parallel vs serial"),
        note=pl.lit("expected: serial mean"),
    )


def kinetic_energy_variance(moments: pl.DataFrame) -> pl.DataFrame:
    """Compare the kinetic energy variance to the canonical value ``dof T**2 / 2``."""
    variants = (
        moments.filter(is_nvt_md)
        .group_by(*VARIANT_COLUMNS, "kind")
        .agg(
            pl.col("group").first(),
            value=pl.col("ke_variance").mean(),
            sem=pl.col("ke_variance").std(ddof=1) / pl.len().sqrt(),
            expected=pl.col("expected_variance").mean(),
            n_replicates=pl.len(),
        )
    )
    return _result(
        variants,
        "kinetic-energy-variance",
        **_within_k_sigma(),
        quantity=pl.format("{} K", "kind"),
        note=pl.format("{} replicates", "n_replicates"),
    )


def energy_conservation(drifts: pl.DataFrame) -> pl.DataFrame:
    """Check the drift and fluctuation of the conserved energy against fixed thresholds."""
    invalid = pl.col("non_finite_energy") | ~pl.all_horizontal(
        pl.col("slope", "fluctuation").is_finite().fill_null(False)
    )
    variants = (
        drifts.filter((protocol == "nve-md") | (is_nvt_md & pl.col("has_thermostat_energy")))
        .group_by(VARIANT_COLUMNS)
        .agg(
            pl.col("group").first(),
            max_slope=pl.col("slope").abs().max(),
            max_fluctuation=pl.col("fluctuation").max(),
            n_replicates=pl.len(),
            n_invalid=invalid.sum(),
        )
    )

    def limit(name: str) -> pl.Expr:
        return pl.col("model").replace_strict(
            {model: limits[name] for model, limits in thresholds.BY_MODEL.items()},
            default=thresholds.DEFAULT[name],
            return_dtype=pl.Float64,
        )

    variants = variants.with_columns(
        max_drift_per_step=limit("max_drift_per_step"),
        max_fluctuation_limit=limit("max_fluctuation"),
        expected=pl.lit(0.0),
        note=pl.when(pl.col("n_invalid") > 0)
        .then(
            pl.format(
                "{} of {} replicates have non-finite energy or fit results",
                "n_invalid",
                "n_replicates",
            )
        )
        .otherwise(pl.format("worst of {} replicates", "n_replicates")),
    )

    def threshold(check: str, quantity: str, value: str, tolerance: str) -> pl.DataFrame:
        return _result(
            variants,
            check,
            quantity=pl.lit(quantity),
            value=pl.col(value),
            tolerance=pl.col(tolerance),
            status=pl.when((pl.col("n_invalid") == 0) & (pl.col(value) <= pl.col(tolerance)))
            .then(pl.lit("pass"))
            .otherwise(pl.lit("fail")),
        )

    return pl.concat(
        [
            threshold("energy-drift", "|dE/dstep| per body", "max_slope", "max_drift_per_step"),
            threshold(
                "energy-fluctuation", "std(E) per body", "max_fluctuation", "max_fluctuation_limit"
            ),
        ]
    )


def run_all(
    jobs: pl.DataFrame,
    stats: pl.DataFrame,
    moments: pl.DataFrame,
    drifts: pl.DataFrame,
    calibration: pl.DataFrame,
) -> pl.DataFrame:
    """Run every applicable check.

    Returns one row per check result, sorted with failures first.
    """
    results = [
        completeness(jobs),
        versus_calibration(stats, calibration, "pressure", is_nvt),
        versus_calibration(stats, calibration, "density", protocol.str.starts_with("npt-")),
        consistency(stats, "pressure-consistency", "pressure", is_nvt),
        consistency(stats, "potential-energy-consistency", "u", is_nvt),
        kinetic_temperature(stats),
        kinetic_energy_variance(moments),
        serial_vs_parallel(stats),
        energy_conservation(drifts),
    ]
    status_rank = {status: index for index, status in enumerate(STATUS_ORDER)}
    return (
        pl.concat(results, how="vertical_relaxed")
        .with_columns(_rank=pl.col("status").replace_strict(status_rank, return_dtype=pl.Int8))
        .sort("_rank", "check", "group", "protocol", "mode", "quantity")
        .drop("_rank")
    )
