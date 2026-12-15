# Copyright (c) 2024-2026 The Regents of the University of Michigan.
# Part of hoomd-rs, released under the BSD 3-Clause License.

"""Build Altair charts from the analysis frames."""

import altair as alt
import numpy as np
import polars as pl
import scipy.stats

from .load import VARIANT_COLUMNS
from .thresholds import EQUILIBRATED_AFTER_FRACTION

alt.data_transformers.disable_max_rows()

FOREGROUND = "#adb5bd"
GRID = "#444444"
REFERENCE = "#ffffff"
BLUE = "#4b78a8"
ORANGE = "#f48618"


@alt.theme.register("darkly", enable=True)
def darkly() -> alt.theme.ThemeConfig:
    """Match the colors of the darkly dashboard theme."""
    axis = {
        "domainColor": FOREGROUND,
        "gridColor": GRID,
        "labelColor": FOREGROUND,
        "tickColor": FOREGROUND,
        "titleColor": FOREGROUND,
    }
    return {
        "config": {
            "background": "transparent",
            "view": {"stroke": GRID},
            "axis": axis,
            "header": {"labelColor": FOREGROUND, "titleColor": FOREGROUND},
            "legend": {"labelColor": FOREGROUND, "titleColor": FOREGROUND},
            "title": {"color": FOREGROUND},
            "mark": {"color": BLUE, "opacity": 1},
            "range": {"category": [BLUE, ORANGE]},
        }
    }


MODE_COLOR = alt.Color("mode:N", title="mode", scale=alt.Scale(domain=["serial", "parallel"]))
LABELS = {
    "pressure": "pressure",
    "density": "density",
    "u": "potential energy per body",
    "t_trans": "translational kinetic temperature",
    "t_rot": "rotational kinetic temperature",
    "e_total": "total energy per body",
}
HISTOGRAM_BINS = 50
DOWNSAMPLE_POINTS = 150
SIGNIFICANT_FIGURES = 6


def no_data(message: str = "No data") -> alt.Chart:
    """A placeholder chart for quantities without data."""
    return (
        alt.Chart(pl.DataFrame({"text": [message]}))
        .mark_text(size=16, color=FOREGROUND)
        .encode(text="text:N")
        .properties(width="container", height=60)
    )


def _row_facet(chart: alt.Chart, data: pl.DataFrame, field: str = "group") -> alt.FacetChart:
    return chart.facet(
        row=alt.Row(f"{field}:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left")),
        data=data,
    ).resolve_scale(y="independent")


def summary(stats: pl.DataFrame, quantity: str, reference: str | None = None) -> alt.Chart:
    """Mean and ``K_SIGMA`` error bars for each protocol and mode, one row per group.

    ``reference`` names a state point column drawn as a horizontal rule.
    """
    # NVE does not sample the state point temperature.
    data = stats.filter(pl.col("quantity") == quantity, pl.col("protocol") != "nve-md")
    if quantity == "density":
        data = data.filter(~pl.col("protocol").str.starts_with("nvt-"))
    if data.is_empty():
        return no_data(f"No {LABELS.get(quantity, quantity)} data")

    tooltip = [
        "group:N",
        "protocol:N",
        "mode:N",
        alt.Tooltip("mean:Q", format=".6g"),
        alt.Tooltip("sem:Q", format=".3g"),
        "n_replicates:Q",
    ]
    base = alt.Chart().encode(
        x=alt.X("protocol:N", title=None),
        xOffset="mode:N",
        color=MODE_COLOR,
    )
    points = base.mark_point(filled=True, size=50).encode(
        y=alt.Y("mean:Q", title=LABELS.get(quantity, quantity), scale=alt.Scale(zero=False)),
        tooltip=tooltip,
    )
    bars = base.mark_errorbar(ticks=True).encode(y=alt.Y("lo:Q", title=None), y2="hi:Q")
    layers = [bars, points]
    if reference is not None:
        layers.insert(
            0,
            alt.Chart()
            .mark_rule(strokeDash=[4, 4], color=REFERENCE)
            .encode(y=alt.Y(f"mean({reference}):Q", title=None)),
        )
    chart = alt.layer(*layers).properties(width=320, height=180)
    return _row_facet(chart, data)


def _compact_series(data: pl.DataFrame, value: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split per-step data into compact rows and a lookup table of job labels.

    Repeating the job labels in every row would dominate the size of the report.
    """
    labels = (
        data.select("job_id", "group", "protocol", "mode", "replicate")
        .unique("job_id")
        .sort("job_id")
        .with_row_index("j")
    )
    rows = (
        downsample(data)
        .join(labels.select("job_id", "j"), on="job_id")
        .select("j", "step", pl.col(value).round_sig_figs(SIGNIFICANT_FIGURES))
    )
    return rows, labels.drop("job_id")


def _series_facet(
    lines: alt.Chart, data: pl.DataFrame, labels: pl.DataFrame, show_equilibrated: bool
) -> alt.FacetChart:
    layers = [lines]
    if show_equilibrated:
        layers.insert(
            0,
            alt.Chart()
            .transform_aggregate(max_step="max(step)")
            .transform_calculate(
                equilibrated_step=f"datum.max_step * {EQUILIBRATED_AFTER_FRACTION}"
            )
            .mark_rule(color=REFERENCE, strokeDash=[4, 4])
            .encode(x=alt.X("equilibrated_step:Q", title=None)),
        )
    chart = alt.layer(*layers).properties(width=220, height=140)
    return (
        chart.facet(
            row=alt.Row("group:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left")),
            column=alt.Column("protocol:N", title=None),
            data=data,
        )
        .transform_lookup(
            lookup="j",
            from_=alt.LookupData(
                data=labels, key="j", fields=["group", "protocol", "mode", "replicate"]
            ),
        )
        .resolve_scale(y="independent")
    )


def _series_lines(value: str, title: str) -> alt.Chart:
    return (
        alt.Chart()
        .mark_line(strokeWidth=0.8)
        .encode(
            x=alt.X("step:Q"),
            y=alt.Y(f"{value}:Q", title=title).scale(zero=False),
            color=MODE_COLOR,
            detail="j:N",
            tooltip=["mode:N", "replicate:N", "step:Q", alt.Tooltip(f"{value}:Q", format=".6g")],
        )
    )


def time_series(logs: pl.DataFrame, quantity: str) -> alt.Chart:
    """Downsampled time series of each replicate, one panel per group and protocol."""
    data = logs.filter(pl.col(quantity).is_not_null())
    if quantity == "density":
        data = data.filter(~pl.col("protocol").str.contains("^(nvt|nve)-"))
    if data.is_empty():
        return no_data(f"No {LABELS.get(quantity, quantity)} data")
    rows, labels = _compact_series(data, quantity)
    lines = _series_lines(quantity, LABELS.get(quantity, quantity))
    return _series_facet(lines, rows, labels, show_equilibrated=True)


def ke_histograms(logs: pl.DataFrame) -> alt.Chart:
    """Kinetic energy histograms of NVT MD protocols compared to the canonical distribution."""
    rows = []
    curves = []
    equilibrated = logs.filter(
        pl.col("equilibrated") & pl.col("protocol").str.starts_with("nvt-md-")
    )
    for kind in ["translational", "rotational"]:
        energy = f"{kind}_kinetic_energy"
        dof = f"{kind}_degrees_of_freedom"
        selected = equilibrated.filter(pl.col(energy).is_not_null() & (pl.col(dof) > 0))
        for (group, protocol), frame in selected.group_by("group", "protocol"):
            values = frame[energy].to_numpy()
            n_dof = float(frame[dof][0])
            temperature = frame["temperature"][0]
            counts, edges = np.histogram(values, bins=HISTOGRAM_BINS, density=True)
            centers = 0.5 * (edges[1:] + edges[:-1])
            key = {"group": group, "protocol": protocol, "kind": kind}
            rows.extend(
                {**key, "x": x, "x2": x2, "density": c}
                for x, x2, c in zip(edges[:-1], edges[1:], counts, strict=True)
            )
            expected = scipy.stats.gamma.pdf(centers, a=n_dof / 2.0, scale=temperature)
            curves.extend(
                {**key, "x": x, "density": y} for x, y in zip(centers, expected, strict=True)
            )

    if not rows:
        return no_data("No NVT MD kinetic energy data")

    histogram = pl.DataFrame(rows)
    curve = pl.DataFrame(curves)
    data = pl.concat(
        [
            histogram.with_columns(layer=pl.lit("measured")),
            curve.with_columns(layer=pl.lit("expected")),
        ],
        how="diagonal",
    ).with_columns(panel=pl.format("{} | {}", pl.col("group"), pl.col("kind")))

    bars = (
        alt.Chart()
        .transform_filter(alt.datum.layer == "measured")
        .mark_rect()
        .encode(
            x=alt.X("x:Q", title="kinetic energy").scale(zero=False),
            x2="x2:Q",
            y=alt.Y("density:Q", title="probability density"),
        )
    )
    line = (
        alt.Chart()
        .transform_filter(alt.datum.layer == "expected")
        .mark_line(color=REFERENCE)
        .encode(x="x:Q", y="density:Q")
    )
    chart = alt.layer(bars, line).properties(width=200, height=120)
    return chart.facet(
        row=alt.Row("panel:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left")),
        column=alt.Column("protocol:N", title=None),
        data=data,
    ).resolve_scale(x="independent", y="independent")


def energy_conservation(logs: pl.DataFrame) -> alt.Chart:
    """Total energy per body relative to its first equilibrated value."""
    data = logs.filter(
        pl.col("equilibrated")
        & pl.col("e_total").is_not_null()
        & ((pl.col("protocol") == "nve-md") | pl.col("has_thermostat_energy"))
    )
    if data.is_empty():
        return no_data("No conserved energy data")
    data = data.sort("job_id", "step").with_columns(
        delta_e=pl.col("e_total") - pl.col("e_total").first().over("job_id")
    )
    rows, labels = _compact_series(data, "delta_e")
    lines = _series_lines("delta_e", "(E - E0) / N")
    return _series_facet(lines, rows, labels, show_equilibrated=False)


def performance(rates: pl.DataFrame) -> alt.Chart:
    """Mean simulation rate of each variant."""
    if rates.is_empty():
        return no_data("No performance data")
    data = rates.group_by(*VARIANT_COLUMNS).agg(
        steps_per_second=pl.col("steps_per_second").mean(),
        n_jobs=pl.len(),
    )
    chart = (
        alt.Chart()
        .mark_bar()
        .encode(
            x=alt.X("protocol:N", title=None),
            xOffset="mode:N",
            y=alt.Y("steps_per_second:Q", title="steps per second"),
            color=MODE_COLOR,
            tooltip=[
                "protocol:N",
                "mode:N",
                alt.Tooltip("steps_per_second:Q", format=".4g"),
                "n_jobs:Q",
            ],
        )
        .properties(width=320, height=180)
    )
    return _row_facet(chart, data)


def downsample(data: pl.DataFrame, points: int = DOWNSAMPLE_POINTS) -> pl.DataFrame:
    """Keep about ``points`` evenly spaced rows of each job."""
    return (
        data.sort("job_id", "step")
        .with_columns(
            _index=pl.int_range(pl.len()).over("job_id"),
            _stride=(pl.len().over("job_id") // points).clip(lower_bound=1),
        )
        .filter(pl.col("_index") % pl.col("_stride") == 0)
        .drop("_index", "_stride")
    )
