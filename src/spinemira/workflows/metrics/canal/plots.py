"""Plot spinal canal metrics and comparisons."""

from typing import Literal

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.pylab import Axes

from spinemira.core.analysis.canal import SpinalCanalMetrics


def plot_spinal_canal_level_metrics(
    metrics: SpinalCanalMetrics | list[SpinalCanalMetrics],
    figsize: tuple[float, float] = (12, 9),
    labels: list[str] | None = None,
    plot_relative: bool = False,
) -> tuple[Figure, np.ndarray]:
    """Plot per-level metrics and their ratios to the reference medians."""
    metrics_list = metrics if isinstance(metrics, list) else [metrics]
    if not metrics_list:
        raise ValueError("at least one metrics file is required")
    if labels is None:
        labels = [f"File {i + 1}" for i in range(len(metrics_list))]
    if len(labels) != len(metrics_list):
        raise ValueError("provide one label per metrics file")
    plot_differences = len(metrics_list) > 1
    level_sets = []
    for entry, label in zip(metrics_list, labels, strict=True):
        levels = entry.get("per_level_metrics")
        if not levels:
            raise ValueError(f"{label}: per-level metrics are required for plotting")
        level_sets.append(levels)

    if plot_differences:
        for levels, label in zip(level_sets[1:], labels[1:], strict=True):
            if not (levels.keys() & level_sets[0].keys()):
                raise ValueError(f"{label}: no comparable levels overlap")
        names = list(level_sets[0])
    else:
        names = list(level_sets[0])
    positions = np.arange(len(names))
    fig, axes = plt.subplots(3, 2, sharex=True, figsize=figsize)
    metric_key = Literal[
        "min_area", "min_rel_area", "min_lr", "min_lr_rel", "min_ap", "min_ap_rel"
    ]
    rows: tuple[tuple[metric_key, metric_key, str], ...] = (
        ("min_area", "min_rel_area", "Minimum area (mm$^2$)"),
        ("min_lr", "min_lr_rel", "Minimum LR width (mm)"),
        ("min_ap", "min_ap_rel", "Minimum AP width (mm)"),
    )
    for (absolute, relative, ylabel), (absolute_ax, relative_ax) in zip(
        rows, axes, strict=True
    ):
        plotted_levels = level_sets[1:] if plot_differences else level_sets
        plotted_labels = labels[1:] if plot_differences else labels
        for levels, label in zip(plotted_levels, plotted_labels, strict=True):
            for ax, key in ((absolute_ax, absolute), (relative_ax, relative)):
                values = []
                for name in names:
                    value = levels[name][key] if name in levels else None
                    if plot_differences:
                        reference = level_sets[0][name][key]
                        if (
                            value is None
                            or reference is None
                            or (plot_relative and reference == 0)
                        ):
                            value = None
                        else:
                            value = value - reference
                            if plot_relative:
                                value = 100 * value / reference
                    values.append(value)
                ax.plot(
                    positions,
                    values,
                    marker="o",
                    label=label,
                )
        if len(metrics_list) > 1:
            absolute_ax.legend()
            relative_ax.legend()
        if plot_differences:
            absolute_ax.axhline(0, color="0.5", linewidth=0.8)
            relative_ax.axhline(0, color="0.5", linewidth=0.8)
        absolute_ax.set_ylabel(
            "Change (%)"
            if plot_differences and plot_relative
            else f"{ylabel} change"
            if plot_differences
            else ylabel
        )
        relative_ax.set_ylabel(
            "Change (%)"
            if plot_differences and plot_relative
            else "Ratio change"
            if plot_differences
            else "Ratio to reference median"
        )

    axes[0, 0].set_title("Absolute minima" + (" change" if plot_differences else ""))
    axes[0, 1].set_title("Normalized minima" + (" change" if plot_differences else ""))
    for ax in axes[-1]:
        ax.set_xticks(positions, names, rotation=45, ha="right")
        ax.set_xlabel(f"Level, reference: {labels[0]}" if plot_differences else "Level")
    fig.tight_layout()
    return fig, axes


def plot_spinal_canal_metrics(
    metrics: SpinalCanalMetrics | list[SpinalCanalMetrics],
    figsize: tuple[float, float] = (10, 9),
    labels: list[str] | None = None,
    plot_relative: bool | None = None,
) -> tuple[Figure, tuple[Axes, Axes, Axes]]:
    """Plot canal measurements or changes from the first input along z."""
    metrics_list = metrics if isinstance(metrics, list) else [metrics]
    if not metrics_list:
        raise ValueError("at least one metrics file is required")
    if labels is None:
        labels = [f"File {i + 1}" for i in range(len(metrics_list))]
    if len(labels) != len(metrics_list):
        raise ValueError("provide one label per metrics file")

    if len(metrics_list) == 1:
        metrics = metrics_list[0]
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
        ylabels = ("Area change (mm$^2$)", "Shape change", "Width change (mm)")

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
