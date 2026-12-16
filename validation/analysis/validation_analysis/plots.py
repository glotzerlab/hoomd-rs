# Copyright (c) 2024-2026 The Regents of the University of Michigan.
# Part of hoomd-rs, released under the BSD 3-Clause License.

"""Build Altair charts from the analysis frames."""

import altair as alt
import polars as pl
import scipy.stats

from . import statistics
from .load import VARIANT_COLUMNS
from .references import KEY_COLUMNS
from .thresholds import EQUILIBRATED_AFTER_FRACTION

alt.data_transformers.disable_max_rows()

FOREGROUND = "#adb5bd"
GRID = "#444444"
REFERENCE = "#ffffff"
REFERENCE_BAND = "#3b444d"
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
}
HISTOGRAM_BINS = 50
DOWNSAMPLE_POINTS = 150


def no_data(message: str = "No data") -> alt.Chart:
    """A placeholder chart for quantities without data."""
    return (
        alt.Chart(pl.DataFrame({"text": [message]}))
        .mark_text(size=16, color=FOREGROUND)
        .encode(text="text:N")
        .properties(width="container", height=60)
    )


def _row_facet(chart: alt.Chart, data: pl.DataFrame) -> alt.FacetChart:
    return chart.facet(
        row=alt.Row("group:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left")),
        data=data,
    ).resolve_scale(y="independent")


def summary(
    stats: pl.DataFrame,
    quantity: str,
    reference: str | None = None,
    *,
    calibration: pl.DataFrame | None = None,
) -> alt.Chart:
    """Mean and ``K_SIGMA`` error bars for each protocol and mode, one row per group.

    ``reference`` names the nominal value drawn as a horizontal rule. Where
    available, the calibration replaces it with the reference mean and a ±1 SEM band.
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
    layers = []
    if calibration is not None:
        data = data.join(calibration, on=KEY_COLUMNS, how="left").with_columns(
            reference_lo=pl.col("reference_mean") - pl.col("reference_sem"),
            reference_hi=pl.col("reference_mean") + pl.col("reference_sem"),
            reference_line=pl.coalesce("reference_mean", reference),
        )
        reference = "reference_line"
        layers.append(
            alt.Chart()
            .transform_filter("isValid(datum.reference_sem)")
            .mark_rect(color=REFERENCE_BAND)
            .encode(
                y=alt.Y("mean(reference_lo):Q", title=None),
                y2=alt.Y2(field="reference_hi", aggregate="mean"),
            )
        )
    if reference is not None:
        layers.append(
            alt.Chart()
            .mark_rule(strokeDash=[4, 4], color=REFERENCE)
            .encode(y=alt.Y(f"mean({reference}):Q", title=None))
        )
    chart = alt.layer(*layers, bars, points).properties(width=320, height=180)
    return _row_facet(chart, data)


def _series(data: pl.DataFrame, value: str, title: str, show_equilibrated: bool) -> alt.Chart:
    """Lines of ``value`` vs. step for each replicate, one panel per group and protocol."""
    data = downsample(data).select("group", "protocol", "mode", "replicate", "step", value)
    lines = (
        alt.Chart()
        .mark_line(strokeWidth=0.8)
        .encode(
            x=alt.X("step:Q"),
            y=alt.Y(f"{value}:Q", title=title).scale(zero=False),
            color=MODE_COLOR,
            detail="replicate:N",
            tooltip=["mode:N", "replicate:N", "step:Q", alt.Tooltip(f"{value}:Q", format=".6g")],
        )
    )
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
    return chart.facet(
        row=alt.Row("group:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left")),
        column=alt.Column("protocol:N", title=None),
        data=data,
    ).resolve_scale(y="independent")


def shown_replicates(logs: pl.DataFrame, results: pl.DataFrame) -> pl.DataFrame:
    """Keep replicate 0, and every replicate of the variants that fail any check."""
    failed = (
        results.filter(pl.col("status") == "fail")
        .with_columns(
            mode=pl.when(pl.col("mode") == "parallel vs serial")
            .then(pl.lit(["serial", "parallel"]))
            .otherwise(pl.concat_list("mode"))
        )
        .explode("mode")
        .select("group", "protocol", "mode")
        .unique()
    )
    return pl.concat(
        [
            logs.filter(pl.col("replicate") == 0),
            logs.filter(pl.col("replicate") != 0).join(
                failed, on=["group", "protocol", "mode"], how="semi"
            ),
        ]
    )


def time_series(logs: pl.DataFrame, results: pl.DataFrame, quantity: str) -> alt.Chart:
    """Downsampled time series of the shown replicates, one panel per group and protocol."""
    data = shown_replicates(logs, results).filter(pl.col(quantity).is_not_null())
    if quantity == "density":
        data = data.filter(~pl.col("protocol").str.contains("^(nvt|nve)-"))
    if data.is_empty():
        return no_data(f"No {LABELS.get(quantity, quantity)} data")
    return _series(data, quantity, LABELS.get(quantity, quantity), show_equilibrated=True)


def ke_histograms(logs: pl.DataFrame) -> alt.Chart:
    """Kinetic energy histograms of NVT MD protocols compared to the canonical distribution."""
    energies = statistics.kinetic_energy(logs).filter(pl.col("protocol").str.starts_with("nvt-md-"))
    if energies.is_empty():
        return no_data("No NVT MD kinetic energy data")

    panel = ["group", "protocol", "kind"]
    low = pl.col("energy").min().over(panel)
    width = (pl.col("energy").max().over(panel) - low) / HISTOGRAM_BINS
    data = (
        energies.with_columns(
            bin=((pl.col("energy") - low) / width).floor().clip(0, HISTOGRAM_BINS - 1),
            low=low,
            width=width,
        )
        .group_by(*panel, "bin")
        .agg(pl.len(), pl.col("low", "width", "dof", "temperature").first())
        .with_columns(
            x=pl.col("low") + pl.col("bin") * pl.col("width"),
            density=pl.col("len") / (pl.col("len").sum().over(panel) * pl.col("width")),
            panel=pl.format("{} | {}", "group", "kind"),
        )
        .with_columns(x2=pl.col("x") + pl.col("width"), center=pl.col("x") + pl.col("width") / 2)
    )
    data = data.with_columns(
        expected=scipy.stats.gamma.pdf(
            data["center"].to_numpy(),
            a=data["dof"].to_numpy() / 2.0,
            scale=data["temperature"].to_numpy(),
        )
    )

    bars = (
        alt.Chart()
        .mark_rect()
        .encode(
            x=alt.X("x:Q", title="kinetic energy").scale(zero=False),
            x2="x2:Q",
            y=alt.Y("density:Q", title="probability density"),
        )
    )
    line = alt.Chart().mark_line(color=REFERENCE).encode(x="center:Q", y="expected:Q")
    chart = alt.layer(bars, line).properties(width=200, height=120)
    return chart.facet(
        row=alt.Row("panel:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left")),
        column=alt.Column("protocol:N", title=None),
        data=data,
    ).resolve_scale(x="independent", y="independent")


def energy_conservation(logs: pl.DataFrame, results: pl.DataFrame) -> alt.Chart:
    """Total energy per body of the shown replicates relative to its first equilibrated value."""
    data = shown_replicates(logs, results).filter(
        pl.col("equilibrated")
        & pl.col("e_total").is_not_null()
        & ((pl.col("protocol") == "nve-md") | pl.col("has_thermostat_energy"))
    )
    if data.is_empty():
        return no_data("No conserved energy data")
    data = data.sort("job_id", "step").with_columns(
        delta_e=pl.col("e_total") - pl.col("e_total").first().over("job_id")
    )
    return _series(data, "delta_e", "(E - E0) / N", show_equilibrated=False)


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
