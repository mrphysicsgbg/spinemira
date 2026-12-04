"""Plot spinal canal metrics and comparisons."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.pylab import Axes

from spinemira.core.analysis.canal import SpinalCanalMetrics


def plot_spinal_canal_metrics(
    metrics: SpinalCanalMetrics,
    figsize: tuple[float, float] = (10, 9),
) -> tuple[Figure, tuple[Axes, Axes, Axes]]:
    """Computed metrics.

    Parameters
    ----------
    metrics : SpinalCanalMetrics
        Metrics to plot
    figsize : tuple[float, float], optional
        Figure size in inches.

    Returns
    -------
    tuple[Figure, tuple[Axes, Axes, Axes]]
        The figure and the area, solidity and width axes, respectively.
    """

    positions = metrics["z_position"]

    fig, (area_ax, shape_ax, width_ax) = plt.subplots(
        3, 1, sharex=True, figsize=figsize
    )

    area_ax.plot(positions, metrics["area"], label="Canal area")
    area_ax.plot(positions, metrics["convex_area"], label="Convex area")
    area_ax.set_ylabel("Area (mm$^2$)")
    area_ax.legend()

    if "solidity" in metrics:
        shape_ax.plot(positions, metrics["solidity"], label="Solidity")
    if "eccentricity" in metrics:
        shape_ax.plot(positions, metrics["eccentricity"], label="Eccentricity")
    shape_ax.legend()
    shape_ax.set_ylabel("Solidity / Eccentricity")

    if "lr" in metrics:
        width_ax.plot(positions, metrics["lr"], label="LR")
    if "ap" in metrics:
        width_ax.plot(positions, metrics["ap"], label="AP")
    width_ax.legend()

    width_ax.set_ylabel("Width (mm)")
    width_ax.set_xlabel("Physical z position (mm)")

    levels = metrics.get("level_coordinates") or {}
    if levels and len(positions):
        lower, upper = min(positions), max(positions)
        visible_levels = sorted(
            (
                (coordinate, name)
                for name, coordinate in levels.items()
                if lower <= coordinate <= upper
            ),
            key=lambda level: level[0],
        )
        if visible_levels:
            width_ax.set_xticks([coordinate for coordinate, _ in visible_levels])
            width_ax.set_xticklabels(
                [name for _, name in visible_levels],
                rotation=45,
                ha="right",
            )

    fig.tight_layout()

    return fig, (area_ax, shape_ax, width_ax)


def plot_spinal_canal_metric_differences(
    metrics_list: list[SpinalCanalMetrics],
    labels: list[str] | None = None,
    plot_relative: bool | None = None,
    figsize: tuple[float, float] = (10, 9),
) -> tuple[Figure, tuple[Axes, Axes, Axes]]:
    """Plot percentage changes relative to the first file, aligned by disc levels.

    Disc coordinates map each comparison's physical positions onto the first file's coordinates by piecewise linear
    interpolation. Measurements are interpolated onto the first file's positions within the shared level and
    measurement ranges; no values are extrapolated. If fewer than two levels are shared, align directly using physical
    z positions.
    """
    if len(metrics_list) < 2:
        raise ValueError("at least two metrics files are required for comparison")
    if labels is None:
        labels = [f"File {i + 1}" for i in range(len(metrics_list))]
    if len(labels) != len(metrics_list):
        raise ValueError("provide one label per metrics file")

    if plot_relative is None:
        plot_relative = False

    def series(metrics, key):
        x = np.asarray(metrics["z_position"], dtype=float)
        y = np.asarray(metrics[key], dtype=float)
        order = np.argsort(x)
        x, y = x[order], y[order]
        return x, y[order]

    baseline = metrics_list[0]
    reference_levels = baseline.get("level_coordinates") or {}
    groups = (("area", "convex_area"), ("solidity", "eccentricity"), ("lr", "ap"))
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=figsize)

    for metrics, label in zip(metrics_list[1:], labels[1:], strict=True):
        other_levels = metrics.get("level_coordinates") or {}
        common = reference_levels.keys() & other_levels.keys()
        pairs = None
        if len(common) >= 2:
            pairs = np.asarray(
                sorted(
                    (float(other_levels[name]), float(reference_levels[name]))
                    for name in common
                )
            )
            if not np.all(np.isfinite(pairs)) or np.any(np.diff(pairs[:, 0]) <= 0):
                raise ValueError(
                    f"{label}: shared level coordinates must be finite and distinct"
                )
            if np.any(np.diff(pairs[:, 1]) <= 0):
                raise ValueError(
                    f"{label}: shared levels must have the same order as the first file"
                )
        plotted = False
        for ax, keys in zip(axes, groups, strict=True):
            for key in keys:
                if key not in baseline or key not in metrics:
                    continue
                x_ref, y_ref = series(baseline, key)
                x_other, y_other = series(metrics, key)
                # Map reference positions back to the comparison's physical
                # coordinates, then interpolate its metric at those positions.
                if pairs is None:
                    inside = np.ones(len(x_ref), dtype=bool)
                    source = x_ref
                else:
                    inside = (x_ref >= pairs[0, 1]) & (x_ref <= pairs[-1, 1])
                    source = np.interp(x_ref[inside], pairs[:, 1], pairs[:, 0])
                in_data = (source >= x_other[0]) & (source <= x_other[-1])
                if not np.any(in_data):
                    continue
                target = x_ref[inside][in_data]
                reference = y_ref[inside][in_data]
                difference = np.interp(source[in_data], x_other, y_other) - reference
                relative_change = np.full(reference.shape, np.nan, dtype=float)
                np.divide(
                    100 * difference,
                    reference,
                    out=relative_change,
                    where=reference != 0,
                )
                ax.plot(
                    target,
                    relative_change if plot_relative else difference,
                    label=f"{label}: {key.replace('_', ' ')}",
                )
                plotted = True
        if not plotted:
            raise ValueError(f"{label}: no comparable measurements overlap")

    if plot_relative:
        ylabels = ("Area change (%)", "Shape change (%)", "Width change (%)")
    else:
        ylabels = ("Area change (mm$^2$)", "Shape change (mm)", "Width change (mm)")

    for ax, ylabel in zip(axes, ylabels, strict=True):
        ax.axhline(0, color="0.5", linewidth=0.8)
        ax.set_ylabel(ylabel)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()

    axes[-1].set_xlabel(f"Physical z position (mm), reference: {labels[0]}")

    if reference_levels:
        low, high = axes[-1].get_xlim()
        visible = sorted(
            (float(value), name)
            for name, value in reference_levels.items()
            if low <= float(value) <= high
        )
        if visible:
            axes[-1].set_xticks([position for position, _ in visible])
            axes[-1].set_xticklabels(
                [name for _, name in visible], rotation=45, ha="right"
            )

    fig.tight_layout()

    return fig, tuple(axes)
