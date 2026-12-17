# Copyright (c) 2024-2026 The Regents of the University of Michigan.
# Part of hoomd-rs, released under the BSD 3-Clause License.

"""Load independent pressure and density calibrations for the report."""

import tomllib
from pathlib import Path

import polars as pl

from .load import GROUP_COLUMNS

KEY_COLUMNS = [*GROUP_COLUMNS, "quantity"]
SCHEMA = {
    "model": pl.String,
    "density_set": pl.Float64,
    "pressure_set": pl.Float64,
    "temperature": pl.Float64,
    "num_bodies": pl.Int64,
    "quantity": pl.String,
    "mean": pl.Float64,
    "sem": pl.Float64,
    "source": pl.String,
}


def read(path: Path) -> pl.DataFrame:
    """Read the calibration table, rejecting incomplete or ambiguous entries."""
    with path.open("rb") as file:
        rows = tomllib.load(file).get("reference", [])
    table = pl.DataFrame(rows, schema=SCHEMA)
    invalid = table.filter(
        pl.any_horizontal(pl.all().is_null())
        | ~pl.col("quantity").is_in(["pressure", "density"])
        | ~pl.col("mean").is_finite()
        | ~pl.col("sem").is_finite()
        | (pl.col("sem") < 0)
        | (pl.col("source").str.strip_chars() == "")
    )
    if not invalid.is_empty():
        msg = f"Invalid calibration in {path}: {invalid.select(KEY_COLUMNS).rows()}"
        raise ValueError(msg)
    if table.select(KEY_COLUMNS).is_duplicated().any():
        msg = f"Duplicate calibration for the same state point and quantity in {path}"
        raise ValueError(msg)
    return table.rename({"mean": "reference_mean", "sem": "reference_sem"})
