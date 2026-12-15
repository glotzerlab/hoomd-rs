# Copyright (c) 2024-2026 The Regents of the University of Michigan.
# Part of hoomd-rs, released under the BSD 3-Clause License.

"""Pass/fail validation checks."""

import math
from collections.abc import Iterable

import polars as pl

from . import statistics, thresholds
from .thresholds import K_SIGMA

SCHEMA = {
    "status": pl.String,
    "check": pl.String,
    "model": pl.String,
    "group": pl.String,
    "protocol": pl.String,
    "mode": pl.String,
    "quantity": pl.String,
    "value": pl.Float64,
    "sem": pl.Float64,
    "expected": pl.Float64,
    "tolerance": pl.Float64,
    "note": pl.String,
}
STATUS_ORDER = ["fail", "insufficient", "warn", "pass"]


def _is_nvt(protocol: pl.Expr) -> pl.Expr:
    return protocol.str.starts_with("nvt-")


def _is_nvt_md(protocol: pl.Expr) -> pl.Expr:
    return protocol.str.starts_with("nvt-md-")


def _row(**kwargs) -> dict:
    return {key: kwargs.get(key) for key in SCHEMA}


def _compare(
    value: float, sem: float | None, expected: float, expected_sem: float | None = 0.0
) -> tuple[str, float | None]:
    """Compare a mean to an expected value within ``K_SIGMA`` combined standard errors."""
    if sem is None or expected_sem is None or math.isnan(sem):
        return "insufficient", None
    tolerance = K_SIGMA * math.sqrt(sem**2 + expected_sem**2)
    status = "pass" if abs(value - expected) <= tolerance else "fail"
    return status, tolerance


def completeness(jobs: pl.DataFrame) -> list[dict]:
    """Warn about variants whose jobs have not all completed."""
    rows = []
    variants = jobs.group_by("model", "group", "protocol", "mode").agg(
        total=pl.len(),
        complete=(pl.col("status") == "complete").sum(),
        running=(pl.col("status") == "running").sum(),
        not_started=(pl.col("status") == "not-started").sum(),
        unreadable_logs=pl.col("unreadable_logs").sum(),
    )
    for variant in variants.iter_rows(named=True):
        note = (
            f"{variant['complete']}/{variant['total']} complete, "
            f"{variant['running']} running, {variant['not_started']} not started"
        )
        if variant["unreadable_logs"]:
            note += f", {variant['unreadable_logs']} log segments still being written"
        rows.append(
            _row(
                status="pass" if variant["complete"] == variant["total"] else "warn",
                check="completeness",
                model=variant["model"],
                group=variant["group"],
                protocol=variant["protocol"],
                mode=variant["mode"],
                value=float(variant["complete"]),
                expected=float(variant["total"]),
                note=note,
            )
        )
    return rows


def versus_reference(
    stats: pl.DataFrame, check: str, quantity: str, reference: str, protocols: pl.Expr
) -> list[dict]:
    """Compare each variant's mean of ``quantity`` to the state point column ``reference``."""
    rows = []
    selected = stats.filter((pl.col("quantity") == quantity) & protocols)
    for variant in selected.iter_rows(named=True):
        expected = variant[reference]
        status, tolerance = _compare(variant["mean"], variant["sem"], expected)
        rows.append(
            _row(
                status=status,
                check=check,
                model=variant["model"],
                group=variant["group"],
                protocol=variant["protocol"],
                mode=variant["mode"],
                quantity=quantity,
                value=variant["mean"],
                sem=variant["sem"],
                expected=expected,
                tolerance=tolerance,
                note=f"{variant['n_replicates']} replicates",
            )
        )
    return rows


def consistency(
    stats: pl.DataFrame, check: str, quantities: Iterable[str], protocols: pl.Expr
) -> list[dict]:
    """Compare each variant to the pooled mean of the other variants in its group."""
    rows = []
    for quantity in quantities:
        selected = stats.filter((pl.col("quantity") == quantity) & protocols)
        for (_group,), variants in selected.group_by("group"):
            if variants.height < 2:  # noqa: PLR2004
                continue
            for index, variant in enumerate(variants.iter_rows(named=True)):
                others = variants.with_row_index("_index").filter(pl.col("_index") != index)
                pooled = statistics.pooled(others, by=["group"])
                if pooled.is_empty():
                    expected, expected_sem = float("nan"), None
                else:
                    expected = pooled["pooled_mean"][0]
                    expected_sem = pooled["pooled_sem"][0]
                status, tolerance = _compare(
                    variant["mean"], variant["sem"], expected, expected_sem
                )
                rows.append(
                    _row(
                        status=status,
                        check=check,
                        model=variant["model"],
                        group=variant["group"],
                        protocol=variant["protocol"],
                        mode=variant["mode"],
                        quantity=quantity,
                        value=variant["mean"],
                        sem=variant["sem"],
                        expected=expected,
                        tolerance=tolerance,
                        note="expected: pooled mean of the other variants",
                    )
                )
    return rows


def serial_vs_parallel(stats: pl.DataFrame) -> list[dict]:
    """Compare serial and parallel executions of each protocol."""
    rows = []
    # NVE does not sample the state point temperature, and density is fixed in NVT.
    selected = stats.filter(
        pl.col("protocol") != "nve-md",
        (pl.col("quantity") != "density") | ~pl.col("protocol").str.starts_with("nvt-"),
    )
    serial = selected.filter(pl.col("mode") == "serial")
    parallel = selected.filter(pl.col("mode") == "parallel")
    joined = serial.join(parallel, on=["group", "protocol", "quantity"], suffix="_parallel")
    for variant in joined.iter_rows(named=True):
        status, tolerance = _compare(
            variant["mean_parallel"], variant["sem_parallel"], variant["mean"], variant["sem"]
        )
        rows.append(
            _row(
                status=status,
                check="serial-vs-parallel",
                model=variant["model"],
                group=variant["group"],
                protocol=variant["protocol"],
                mode="parallel vs serial",
                quantity=variant["quantity"],
                value=variant["mean_parallel"],
                sem=variant["sem_parallel"],
                expected=variant["mean"],
                tolerance=tolerance,
                note="expected: serial mean",
            )
        )
    return rows


def kinetic_energy_variance(moments: pl.DataFrame) -> list[dict]:
    """Compare the kinetic energy variance to the canonical value ``dof T**2 / 2``."""
    rows = []
    selected = moments.filter(_is_nvt_md(pl.col("protocol")))
    variants = selected.group_by("model", "group", "protocol", "mode", "kind").agg(
        mean=pl.col("ke_variance").mean(),
        sem=pl.col("ke_variance").std(ddof=1) / pl.len().sqrt(),
        expected=pl.col("expected_variance").mean(),
        n_replicates=pl.len(),
    )
    for variant in variants.iter_rows(named=True):
        status, tolerance = _compare(variant["mean"], variant["sem"], variant["expected"])
        rows.append(
            _row(
                status=status,
                check="kinetic-energy-variance",
                model=variant["model"],
                group=variant["group"],
                protocol=variant["protocol"],
                mode=variant["mode"],
                quantity=f"{variant['kind']} K",
                value=variant["mean"],
                sem=variant["sem"],
                expected=variant["expected"],
                tolerance=tolerance,
                note=f"{variant['n_replicates']} replicates",
            )
        )
    return rows


def energy_conservation(drifts: pl.DataFrame) -> list[dict]:
    """Check the drift and fluctuation of the conserved energy against fixed thresholds."""
    if drifts.is_empty():
        return []

    rows = []
    selected = drifts.filter(
        (pl.col("protocol") == "nve-md")
        | (_is_nvt_md(pl.col("protocol")) & pl.col("has_thermostat_energy"))
    )
    variants = selected.group_by("model", "group", "protocol", "mode").agg(
        max_slope=pl.col("slope").abs().max(),
        max_fluctuation=pl.col("fluctuation").max(),
        n_replicates=pl.len(),
    )
    for variant in variants.iter_rows(named=True):
        limits, is_fallback = thresholds.get(variant["model"])
        note = f"worst of {variant['n_replicates']} replicates"
        if is_fallback:
            note += "; fallback threshold"
        common = {
            "model": variant["model"],
            "group": variant["group"],
            "protocol": variant["protocol"],
            "mode": variant["mode"],
            "expected": 0.0,
            "note": note,
        }
        rows.append(
            _row(
                status="pass" if variant["max_slope"] <= limits.max_drift_per_step else "fail",
                check="energy-drift",
                quantity="|dE/dstep| per body",
                value=variant["max_slope"],
                tolerance=limits.max_drift_per_step,
                **common,
            )
        )
        rows.append(
            _row(
                status="pass" if variant["max_fluctuation"] <= limits.max_fluctuation else "fail",
                check="energy-fluctuation",
                quantity="std(E) per body",
                value=variant["max_fluctuation"],
                tolerance=limits.max_fluctuation,
                **common,
            )
        )
    return rows


def run_all(
    jobs: pl.DataFrame,
    stats: pl.DataFrame,
    moments: pl.DataFrame,
    drifts: pl.DataFrame,
) -> pl.DataFrame:
    """Run every applicable check.

    Returns one row per check result, sorted with failures first.
    """
    protocol = pl.col("protocol")
    rows = completeness(jobs)
    if stats.is_empty():
        return _sorted(rows)

    rows += [
        *versus_reference(
            stats, "pressure-vs-reference", "pressure", "pressure_set", _is_nvt(protocol)
        ),
        *versus_reference(
            stats,
            "density-vs-reference",
            "density",
            "density_set",
            protocol.str.starts_with("npt-"),
        ),
        *consistency(stats, "pressure-consistency", ["pressure"], _is_nvt(protocol)),
        *consistency(stats, "potential-energy-consistency", ["u"], _is_nvt(protocol)),
        *versus_reference(
            stats, "kinetic-temperature", "t_trans", "temperature", _is_nvt_md(protocol)
        ),
        *versus_reference(
            stats, "kinetic-temperature", "t_rot", "temperature", _is_nvt_md(protocol)
        ),
        *kinetic_energy_variance(moments),
        *serial_vs_parallel(stats),
        *energy_conservation(drifts),
    ]
    return _sorted(rows)


def _sorted(rows: list[dict]) -> pl.DataFrame:
    """Collect check results into a frame with failures first."""
    status_rank = {status: index for index, status in enumerate(STATUS_ORDER)}
    return (
        pl.DataFrame(rows, schema=SCHEMA)
        .with_columns(_rank=pl.col("status").replace_strict(status_rank, return_dtype=pl.Int8))
        .sort("_rank", "check", "group", "protocol", "mode", "quantity")
        .drop("_rank")
    )
