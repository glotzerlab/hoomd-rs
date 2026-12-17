# Copyright (c) 2024-2026 The Regents of the University of Michigan.
# Part of hoomd-rs, released under the BSD 3-Clause License.

"""Discover jobs in the workspace and load their logs."""

import json
from pathlib import Path

import polars as pl
import polars.exceptions

from .thresholds import EQUILIBRATED_AFTER_FRACTION

STATE_POINT_FILE = "signac_statepoint.json"
STATE_POINT_COLUMNS = [
    "model",
    "protocol",
    "density_set",
    "pressure_set",
    "temperature",
    "num_bodies",
    "replicate",
    "parallel",
]
GROUP_COLUMNS = ["model", "density_set", "pressure_set", "temperature", "num_bodies"]
VARIANT_COLUMNS = [*GROUP_COLUMNS, "protocol", "mode"]


def _status(directory: Path) -> str:
    if (directory / "trajectory.gsd").exists():
        return "complete"
    if (directory / "trajectory.in-progress.gsd").exists():
        return "running"
    return "not-started"


def _group_label() -> pl.Expr:
    return pl.format(
        "{} density={} P={} T={} N={}",
        pl.col("model"),
        pl.col("density_set").round_sig_figs(4),
        pl.col("pressure_set").round_sig_figs(4),
        pl.col("temperature").round_sig_figs(4),
        pl.col("num_bodies"),
    )


def _log_files(directory: Path) -> list[str]:
    """List numbered Parquet segments in the order they were written."""
    segments = []
    for path in directory.glob("log.parquet.*"):
        suffix = path.name.removeprefix("log.parquet.")
        if suffix.isascii() and suffix.isdecimal():
            segments.append((int(suffix), str(path)))
    return [path for _, path in sorted(segments)]


def discover(workspace: Path) -> pl.DataFrame:
    """Find all jobs in the workspace.

    Returns one row per job with the state point, its log files, and its status.
    """
    rows = []
    for state_point_file in sorted(Path(workspace).glob(f"*/{STATE_POINT_FILE}")):
        directory = state_point_file.parent
        state_point = json.loads(state_point_file.read_text())
        state_point["density_set"] = state_point.pop("density")
        state_point["pressure_set"] = state_point.pop("pressure")
        rows.append(
            {
                "job_id": directory.name,
                **state_point,
                "status": _status(directory),
                "log_files": _log_files(directory),
            }
        )

    if not rows:
        msg = f"No jobs in `{workspace}`."
        raise RuntimeError(msg)
    jobs = pl.DataFrame(
        rows,
        schema_overrides={
            "density_set": pl.Float64,
            "pressure_set": pl.Float64,
            "temperature": pl.Float64,
        },
    ).with_columns(
        mode=pl.when(pl.col("parallel")).then(pl.lit("parallel")).otherwise(pl.lit("serial")),
        group=_group_label(),
    )
    # Chart facets use the display label, so disambiguate state points that round alike.
    return jobs.with_columns(
        group=pl.when(pl.struct(GROUP_COLUMNS).n_unique().over("group") > 1)
        .then(
            pl.format(
                "{} (exact density={}, P={}, T={})",
                "group",
                "density_set",
                "pressure_set",
                "temperature",
            )
        )
        .otherwise(pl.col("group"))
    )


def _is_readable(path: str) -> bool:
    """Check whether a log segment is complete.

    Segments that are still being written have no parquet footer.
    """
    try:
        pl.read_parquet_schema(path)
    except (polars.exceptions.ComputeError, OSError):
        return False
    return True


def _read_job_logs(job_id: str, log_files: list[str]) -> pl.DataFrame | None:
    """Read and stitch readable segments listed in segment-number order."""
    frames = [pl.read_parquet(path) for path in log_files if _is_readable(path)]
    if not frames:
        return None

    # A restart from a checkpoint might repeat the steps logged after that checkpoint.
    stitched = (
        pl.concat(frames, how="vertical_relaxed")
        .with_row_index("_order")
        .sort("step", "_order")
        .unique("step", keep="last", maintain_order=True)
        .drop("_order")
        .with_columns(job_id=pl.lit(job_id))
    )
    return stitched


def read_logs(jobs: pl.DataFrame) -> pl.DataFrame:
    """Read the logs of all jobs and add the state point and derived columns."""
    frames = [
        frame
        for job_id, log_files in jobs.select("job_id", "log_files").iter_rows()
        if (frame := _read_job_logs(job_id, log_files)) is not None
    ]
    if not frames:
        msg = "No readable logs in the workspace."
        raise RuntimeError(msg)

    logs = pl.concat(frames, how="vertical_relaxed")
    state_points = jobs.select("job_id", *STATE_POINT_COLUMNS, "mode", "group")
    logs = logs.join(state_points, on="job_id", how="left")

    n = pl.col("num_bodies").cast(pl.Float64)
    kinetic = pl.col("translational_kinetic_energy").fill_null(0.0) + pl.col(
        "rotational_kinetic_energy"
    ).fill_null(0.0)
    thermostat = pl.col("translational_thermostat_energy").fill_null(0.0) + pl.col(
        "rotational_thermostat_energy"
    ).fill_null(0.0)

    logs = logs.with_columns(
        u=pl.col("potential_energy") / n,
        t_trans=2.0
        * pl.col("translational_kinetic_energy")
        / pl.col("translational_degrees_of_freedom"),
        t_rot=2.0 * pl.col("rotational_kinetic_energy") / pl.col("rotational_degrees_of_freedom"),
        e_total=pl.when(pl.col("translational_kinetic_energy").is_not_null())
        .then((pl.col("potential_energy") + kinetic + thermostat) / n)
        .otherwise(None),
        has_thermostat_energy=pl.col("translational_thermostat_energy").is_not_null(),
    )

    logs = logs.with_columns(
        equilibrated_step=(pl.col("step").max().over("job_id") * EQUILIBRATED_AFTER_FRACTION).cast(
            pl.UInt64
        )
    ).with_columns(equilibrated=pl.col("step") > pl.col("equilibrated_step"))

    return logs


def _add_unreadable_logs(jobs: pl.DataFrame) -> pl.DataFrame:
    """Add the number of log segments that are still being written to each job."""
    unreadable = [
        sum(not _is_readable(path) for path in log_files) for log_files in jobs["log_files"]
    ]
    return jobs.with_columns(unreadable_logs=pl.Series(unreadable, dtype=pl.Int64))


def load(workspace: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Discover the jobs in ``workspace`` and load their logs.

    Returns ``(jobs, logs)``. ``logs`` has one row per logged step of every job, with
    the state point columns and derived quantities:

    - ``u``: potential energy per body.
    - ``t_trans``, ``t_rot``: translational and rotational kinetic temperatures.
    - ``e_total``: total energy per body, including thermostat energies when logged.
    - ``equilibrated``: whether the step is in the equilibrated part of the job.
    """
    jobs = discover(Path(workspace))
    return _add_unreadable_logs(jobs), read_logs(jobs)
