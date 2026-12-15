"""A4 report pages for the complete workflow.

Each page builder returns a Matplotlib figure, making it straightforward to add
or replace pages without changing the workflow graph.
"""

import colorsys
from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import textwrap

import numpy as np
import SimpleITK as sitk
from scipy.stats.mstats import winsorize

from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from fileformats.application import Json
from fileformats.core import FileSet
from fileformats.medimage import NiftiGz
from pydra.compose import python

from spinemira.io.mids import (
    extract_entities_from_path,
    file_name_from_entities,
    get_stem,
)
from spinemira.workflows.metrics.canal.cli import _comparison_labels
from spinemira.io.mids import FILE_NAME_ENTITY_KEYS

A4_PAPER_SIZE = (8.27, 11.69)
REPORT_IMAGE_DPI = 300
TABLE_VARIABLE_COLUMN_WIDTH = 0.32
METADATA_PLOTS_PER_PAGE = 6


@dataclass(frozen=True)
class ReportEntry:
    image: Path
    segmentation: Path
    straight_image: Path
    straight_segmentation: Path
    canal_metrics: Path


@python.define(outputs=["files"])
def create_grouped_reports(
    image_paths: list[Path],
    segmentations: list[NiftiGz],
    straight_images: list[NiftiGz],
    straight_segmentations: list[NiftiGz],
    canal_metrics: list[Json],
    output_directory: Path,
    group_keys: list[str] | None = None,
    overwrite: bool = True,
    output_file: Path | None = None,
    sort_order: dict[str, list[str]] | None = None,
    reference_match_keys: dict[str, str] | None = None,
    table_data: list[Json] | None = None,
    participant_table_columns: list[str] | None = None,
    plot_data: list[Json] | None = None,
    plot_columns: dict[str, dict[str, str]] | None = None,
    participant_plot_columns: list[str] | None = None,
) -> list[FileSet]:
    """Group the completed selected images by filename entities and publish PDFs."""

    allowed = set(FILE_NAME_ENTITY_KEYS) | {"suffix"}
    if reference_match_keys is not None and (
        not isinstance(reference_match_keys, dict)
        or any(
            key not in allowed or not isinstance(value, str)
            for key, value in reference_match_keys.items()
        )
    ):
        raise ValueError(
            "report.reference_match_keys must map filename entity keys to strings"
        )

    if sort_order is not None and (
        not isinstance(sort_order, dict)
        or any(
            key not in allowed
            or not isinstance(values, list)
            or not all(isinstance(value, str) for value in values)
            or len(values) != len(set(values))
            for key, values in sort_order.items()
        )
    ):
        raise ValueError(
            "report.sort_order must map filename entity keys to lists of unique strings"
        )

    if group_keys is not None and (
        not group_keys
        or len(set(group_keys)) != len(group_keys)
        or "sub" not in group_keys
        or any(key not in allowed for key in group_keys)
    ):
        raise ValueError(
            "report.group_keys must contain sub and unique filename entity keys (including suffix if desired)"
        )

    if table_data is not None and len(table_data) != len(image_paths):
        raise ValueError("Provide one report table entry per input image")
    if plot_data is not None and len(plot_data) != len(image_paths):
        raise ValueError("Provide one report plot entry per input image")
    plot_by_path = (
        {path: data.fspath for path, data in zip(image_paths, plot_data, strict=True)}
        if plot_data is not None
        else None
    )
    table_by_path = (
        {path: data.fspath for path, data in zip(image_paths, table_data, strict=True)}
        if table_data is not None
        else None
    )
    groups: dict[tuple[str, ...], list[ReportEntry]] = {}
    for image_path, segmentation, straight, straight_segmentation, metrics in zip(
        image_paths,
        segmentations,
        straight_images,
        straight_segmentations,
        canal_metrics,
        strict=True,
    ):
        entities = extract_entities_from_path(image_path)
        missing = [key for key in (group_keys or []) if not entities.get(key)]
        if missing:
            raise ValueError(
                f"{image_path.name}: missing report grouping keys: {', '.join(missing)}"
            )

        key = (
            tuple(entities[name] for name in group_keys)
            if group_keys is not None
            else (str(image_path),)
        )
        groups.setdefault(key, []).append(
            ReportEntry(
                image_path,
                segmentation.fspath,
                straight.fspath,
                straight_segmentation.fspath,
                metrics.fspath,
            )
        )

    if output_file is not None and (group_keys is not None or len(groups) != 1):
        raise ValueError("output_file requires exactly one input and no group_keys")

    outputs = []
    destinations = set()
    for key, entries in sorted(groups.items()):
        if group_keys is not None:
            group_entities = dict(zip(group_keys, key, strict=True))
            name = file_name_from_entities(
                group_entities,
                suffix=group_entities.get("suffix", "report"),
                extension=".pdf",
                additional_suffixes="report" if "suffix" in group_entities else None,
            )
        else:
            name = f"{get_stem(entries[0].image)}_report.pdf"

        destination = (
            output_file if output_file is not None else output_directory / name
        )

        if destination in destinations:
            raise ValueError(
                f"Multiple inputs resolve to the same report: {destination}"
            )

        destinations.add(destination)

        if overwrite or not destination.exists():
            _write_report(
                destination,
                _sort_report_entries(entries, sort_order),
                reference_match_keys,
                table_by_path,
                participant_table_columns,
                plot_by_path,
                plot_columns,
                participant_plot_columns,
            )

        outputs.append(FileSet(destination))

    return outputs


def _sort_report_entries(entries: list[ReportEntry], sort_order):
    """Sort by configured entity priorities, then by path."""
    priorities = {
        key: {value: index for index, value in enumerate(values)}
        for key, values in (sort_order or {}).items()
    }

    def sort_key(entry):
        entities = extract_entities_from_path(entry.image)
        return tuple(
            ranks.get(entities.get(key), len(ranks))
            for key, ranks in priorities.items()
        ) + (str(entry.image),)

    return sorted(entries, key=sort_key)


def _sagittal(image_path, segmentation_path):
    image = sitk.DICOMOrient(sitk.ReadImage(str(image_path)), "LPS")
    labels = sitk.ReadImage(str(segmentation_path))
    labels = sitk.Resample(
        labels,
        image,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        labels.GetPixelID(),
    )
    values = sitk.GetArrayFromImage(image)
    mask = sitk.GetArrayFromImage(labels)
    middle = values.shape[2] // 2
    return values[:, :, middle], mask[:, :, middle], image.GetSpacing()


def _slice_contrast_limits(pixels):
    """Find display limits by winsorizing finite foreground intensities."""
    values = np.asarray(pixels, dtype=float)
    foreground = np.isfinite(values) & (values != 0)
    if not foreground.any():
        return 0.0, 1.0
    clipped = winsorize(values[foreground], limits=(0.05, 0.05))
    low, high = clipped.min(), clipped.max()
    if low == high:
        return float(low) - 0.5, float(high) + 0.5
    return float(low), float(high)


def _annotate_canal_levels(ax, positions, level_coordinates):
    """Draw level-window boundaries on a horizontal physical-z axis."""
    if not positions or not level_coordinates:
        return

    levels = sorted(level_coordinates.items(), key=lambda item: item[1])
    low, high = min(positions), max(positions)
    centers = [coordinate for _, coordinate in levels]

    if len(centers) > 1:
        mean_spacing = (centers[-1] - centers[0]) / (len(centers) - 1)
        boundaries = [centers[0] - mean_spacing / 2]
        boundaries.extend(
            (left + right) / 2 for left, right in zip(centers, centers[1:])
        )
        boundaries.append(centers[-1] + mean_spacing / 2)
        for boundary in boundaries:
            if low <= boundary <= high:
                ax.axvline(boundary, color="0.6", linestyle=":", linewidth=0.8)

    visible = [
        (name, coordinate) for name, coordinate in levels if low <= coordinate <= high
    ]
    if visible:
        ax.set_xticks(
            [coordinate for _, coordinate in visible],
            [name.removeprefix("DISC_").replace("_", "–") for name, _ in visible],
            fontsize=8,
            rotation=90,
        )


def _include_zero_on_y_axis(ax):
    """Expand an automatically scaled y-axis to include zero."""
    low, high = ax.get_ylim()
    ax.set_ylim(min(low, 0), max(high, 0))


def _grouped_image_page(
    entries: list[ReportEntry],
    subject_id,
    *,
    labels=None,
    show_heading=True,
    straightened=False,
):
    """Render each image with and without its segmentation."""
    row_count = 4 if show_heading else 5

    fig, axes = plt.subplots(row_count, 2, figsize=A4_PAPER_SIZE, squeeze=False)
    for ax in axes[len(entries) :].flat:
        ax.axis("off")

    if show_heading:
        fig.suptitle("Spinemira: Subject report", fontsize=20, x=0.1, y=0.98, ha="left")
        fig.text(
            0.1,
            0.945,
            f"Subject: {subject_id}",
            ha="left",
            va="top",
            fontsize=12,
            color="#707070",
        )

    rows = [
        _sagittal(entry.straight_image, entry.straight_segmentation)
        if straightened
        else _sagittal(entry.image, entry.segmentation)
        for entry in entries
    ]
    segmentation_labels = sorted(
        {label for _, mask, _ in rows for label in np.unique(mask) if label != 0}
    )

    colors = {
        label: colorsys.hsv_to_rgb(i / len(segmentation_labels), 1.0, 1.0)
        for i, label in enumerate(segmentation_labels)
    }

    if labels is None:
        labels = _comparison_labels([entry.image for entry in entries])

    for label, row_axes, (pixels, mask, spacing) in zip(
        labels, axes[: len(entries)], rows, strict=True
    ):
        vmin, vmax = _slice_contrast_limits(pixels)
        kind = "Straightened" if straightened else "Original"
        for ax, title, show_segmentation in zip(
            row_axes, (kind, f"{kind} with segmentation"), (False, True), strict=True
        ):
            aspect = spacing[2] / spacing[1]
            ax.imshow(pixels, cmap="gray", aspect=aspect, vmin=vmin, vmax=vmax)
            if show_segmentation:
                overlay = np.zeros((*mask.shape, 4), dtype=float)
                for segmentation_label, color in colors.items():
                    overlay[mask == segmentation_label] = (*color, 0.7)
                ax.imshow(overlay, aspect=aspect, interpolation="nearest")
            ax.set_title(title, fontsize=9)
            ax.set_anchor("N")
            ax.axis("off")
            ax.invert_yaxis()

        if label is not None:
            row_axes[0].set_ylabel(label, fontsize=8, rotation=90, labelpad=8)
            row_axes[0].set_axis_on()
            row_axes[0].xaxis.set_visible(False)
            row_axes[0].yaxis.set_visible(True)
            row_axes[0].set_yticks([])
            row_axes[0].spines[:].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.87 if show_heading else 1), h_pad=3)
    return fig


def _format_table_value(value) -> str:
    if value is None:
        return ""

    text = str(value)

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or len(text) <= 10
    ):
        return text

    number = Decimal(text)

    for precision in range(9, 0, -1):
        formatted = format(number, f".{precision}g")
        if len(formatted) <= 10:
            return formatted

    return format(number, ".0e")


def apply_table_style(table):
    """Apply consistent typography, shading, and borders to a report table."""
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_edgecolor("#d5dce2")
        cell.set_linewidth(0.5)
        if row_index == 0:
            cell.set_facecolor("#34495e")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#f2f5f7" if row_index % 2 == 0 else "white")
            cell.get_text().set_color("#263746")
        if column_index == 0:
            cell.get_text().set_ha("left")


def _report_table_page(
    subject_id, labels, table_rows=None, participant_columns=None, *, show_heading=True
):
    """Render the report heading and transposed participant and image tables."""
    fig = plt.figure(figsize=A4_PAPER_SIZE)

    if show_heading:
        fig.suptitle("Spinemira: Subject report", fontsize=20, x=0.1, y=0.98, ha="left")
        fig.text(
            0.1,
            0.945,
            f"Subject: {subject_id}",
            ha="left",
            va="top",
            fontsize=12,
            color="#707070",
        )

    participant_columns = participant_columns or []
    participant_metrics = (
        [key for key in table_rows[0] if key in participant_columns]
        if table_rows and show_heading
        else []
    )

    image_metrics = (
        [key for key in table_rows[0] if key not in participant_columns]
        if table_rows
        else []
    )

    def wrap_headers(titles):
        value_width = (1 - TABLE_VARIABLE_COLUMN_WIDTH) / len(titles)

        max_chars = max(4, int(0.84 * A4_PAPER_SIZE[0] * 72 * value_width / 4.5))
        return [
            textwrap.fill(str(title), width=max_chars, break_long_words=True)
            for title in titles
        ]

    table_top = 0.86 if show_heading else 0.97
    participant_height = (
        min(0.35, 0.03 * (len(participant_metrics) + 1)) if participant_metrics else 0
    )

    image_headers = wrap_headers(labels) if image_metrics else []
    image_lines = max((header.count("\n") + 1 for header in image_headers), default=1)

    image_height = (
        min(0.45, 0.03 * (len(image_metrics) + image_lines)) if image_metrics else 0
    )
    gap = 0.015 if participant_height and image_height else 0
    table_bottom = table_top - participant_height - gap - image_height

    def add_table(position, titles, metrics, rows):
        table_axes = fig.add_axes(position)
        table_axes.axis("off")
        table = table_axes.table(
            cellText=[
                [key, *(_format_table_value(row[key]) for row in rows)]
                for key in metrics
            ],
            colLabels=["Variable", *titles],
            colWidths=[TABLE_VARIABLE_COLUMN_WIDTH]
            + [(1 - TABLE_VARIABLE_COLUMN_WIDTH) / len(titles)] * len(titles),
            cellLoc="center",
            loc="center",
            bbox=(0, 0, 1, 1),
        )
        header_lines = max(title.count("\n") + 1 for title in titles)
        for column in range(len(titles) + 1):
            cell = table[(0, column)]
            cell.set_height(cell.get_height() * header_lines)
        apply_table_style(table)

    if participant_metrics:
        add_table(
            (0.08, table_top - participant_height, 0.84, participant_height),
            ["Participant"],
            participant_metrics,
            [table_rows[0]],
        )

    if image_metrics:
        add_table(
            (0.08, table_bottom, 0.84, image_height),
            image_headers,
            image_metrics,
            table_rows,
        )

    return fig


def _set_metric_plot_layout(fig):
    """Use the same plot area and spacing on all metric pages."""
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.1, top=0.87, hspace=0.5)


def _canal_page(metrics, image_name=None):
    """Plot each metric separately against shared horizontal physical z positions."""

    metrics_list = metrics if isinstance(metrics, list) else [metrics]
    names = image_name if isinstance(image_name, list) else [image_name or "Input"]

    if len(names) != len(metrics_list):
        raise ValueError("Provide one name per metrics input")

    fig, axs = plt.subplots(6, 1, figsize=A4_PAPER_SIZE, sharex=True)
    fig.suptitle("Spinal canal metrics")

    all_positions = [
        position for entry in metrics_list for position in entry.get("z_position", [])
    ]

    reference_levels = next(
        (
            entry["level_coordinates"]
            for entry in metrics_list
            if entry.get("level_coordinates")
        ),
        None,
    )

    colors = plt.get_cmap("tab10")
    definitions = (
        ("area", "Canal area (mm$^2$)"),
        ("convex_area", "Convex area (mm$^2$)"),
        ("lr", "LR width (mm)"),
        ("ap", "AP width (mm)"),
        ("solidity", "Solidity"),
        ("eccentricity", "Eccentricity"),
    )
    handles = {}
    for ax, (key, ylabel) in zip(axs.flat, definitions, strict=True):
        for index, (entry, name) in enumerate(zip(metrics_list, names, strict=True)):
            positions, values = entry.get("z_position", []), entry.get(key)
            if (
                isinstance(values, list)
                and len(values) == len(positions)
                and len(values)
            ):
                (line,) = ax.plot(
                    positions, values, color=colors(index % 10), label=name
                )
                handles.setdefault(index, line)
        if not ax.lines:
            ax.text(0.5, 0.5, "No data available", transform=ax.transAxes, ha="center")
        ax.set_ylabel(ylabel)
        ax.grid(True)
        _annotate_canal_levels(ax, all_positions, reference_levels)
        _include_zero_on_y_axis(ax)

    axs[0].tick_params(top=True, labeltop=True)
    axs[-1].tick_params(bottom=True, labelbottom=True)

    axs[-1].set_xlabel("Level" if reference_levels else "Physical z position (mm)")

    if handles:
        fig.legend(
            [handles[i] for i in sorted(handles)],
            [names[i] for i in sorted(handles)],
            loc="upper center",
            bbox_to_anchor=(0.5, 0.95),
            fontsize="small",
            ncol=3,
        )

    if reference_levels and any(
        entry.get("level_coordinates") not in (None, reference_levels)
        for entry in metrics_list
    ):
        fig.text(
            0.5,
            0.01,
            "Level markers use the first input with level coordinates.",
            ha="center",
            fontsize=8,
        )

    _set_metric_plot_layout(fig)

    return fig


def _relative_canal_page(metrics, names, paths, match_keys=None):
    """Plot percentage changes from the first series on its physical-z axis."""
    fig, axs = plt.subplots(6, 1, figsize=A4_PAPER_SIZE, sharex=True)
    fig.suptitle(f"Spinal canal change (%) — reference: {names[0]}")
    reference = metrics[0]
    ref_entities = extract_entities_from_path(paths[0])
    ref_levels = reference.get("level_coordinates") or {}
    definitions = (
        ("area", "Canal area"),
        ("convex_area", "Convex area"),
        ("lr", "LR width"),
        ("ap", "AP width"),
        ("solidity", "Solidity"),
        ("eccentricity", "Eccentricity"),
    )
    handles = {}
    reference_matches = all(
        ref_entities.get(key) == value for key, value in (match_keys or {}).items()
    )
    for index, (entry, name) in enumerate(
        zip(metrics[1:], names[1:], strict=True), start=1
    ):
        if not reference_matches:
            continue

        levels = entry.get("level_coordinates") or {}
        common = ref_levels.keys() & levels.keys()
        pairs = None

        if len(common) >= 2:
            pairs = np.asarray(
                sorted((float(levels[key]), float(ref_levels[key])) for key in common)
            )
            if (
                not np.all(np.isfinite(pairs))
                or np.any(np.diff(pairs[:, 0]) <= 0)
                or np.any(np.diff(pairs[:, 1]) <= 0)
            ):
                continue

        for ax, (key, _) in zip(axs, definitions, strict=True):
            x_ref = np.asarray(reference.get("z_position", []), dtype=float)
            y_ref = np.asarray(reference.get(key, []), dtype=float)
            x_other = np.asarray(entry.get("z_position", []), dtype=float)
            y_other = np.asarray(entry.get(key, []), dtype=float)
            if (
                not len(x_ref)
                or not len(x_other)
                or len(x_ref) != len(y_ref)
                or len(x_other) != len(y_other)
            ):
                continue
            valid_ref = np.isfinite(x_ref) & np.isfinite(y_ref) & (y_ref != 0)
            valid_other = np.isfinite(x_other) & np.isfinite(y_other)
            x_ref, y_ref = x_ref[valid_ref], y_ref[valid_ref]
            x_other, y_other = x_other[valid_other], y_other[valid_other]

            if not len(x_ref) or not len(x_other):
                continue

            order = np.argsort(x_ref)
            x_ref, y_ref = x_ref[order], y_ref[order]
            order = np.argsort(x_other)
            x_other, y_other = x_other[order], y_other[order]
            inside = (
                np.ones(len(x_ref), dtype=bool)
                if pairs is None
                else (x_ref >= pairs[0, 1]) & (x_ref <= pairs[-1, 1])
            )
            target, base = x_ref[inside], y_ref[inside]
            source = (
                target if pairs is None else np.interp(target, pairs[:, 1], pairs[:, 0])
            )
            overlap = (source >= x_other[0]) & (source <= x_other[-1])
            if not overlap.any():
                continue
            change = (
                100
                * (np.interp(source[overlap], x_other, y_other) - base[overlap])
                / base[overlap]
            )
            (line,) = ax.plot(
                target[overlap],
                change,
                color=plt.get_cmap("tab10")(index % 10),
                label=name,
            )
            handles.setdefault(index, line)

    for ax, (_, title) in zip(axs, definitions, strict=True):
        ax.set_ylabel(f"{title}\nchange (%)")
        if not ax.lines:
            ax.text(0.5, 0.5, "No comparable data", transform=ax.transAxes, ha="center")
        _annotate_canal_levels(ax, reference.get("z_position", []), ref_levels)
        _include_zero_on_y_axis(ax)
        ax.grid(True)

    axs[0].tick_params(top=True, labeltop=True)
    axs[-1].tick_params(bottom=True, labelbottom=True)

    axs[-1].set_xlabel("Level" if ref_levels else "Physical z position (mm)")

    if handles:
        fig.legend(
            [handles[i] for i in sorted(handles)],
            [names[i] for i in sorted(handles)],
            loc="upper center",
            bbox_to_anchor=(0.5, 0.95),
            fontsize="small",
            ncol=3,
        )

    _set_metric_plot_layout(fig)

    return fig


def _metadata_plot_page(plot_columns, rows, labels, participant_columns=None):
    """Plot mapped scalar values by configured index for each image."""

    fig, axes = plt.subplots(
        METADATA_PLOTS_PER_PAGE, 1, figsize=A4_PAPER_SIZE, squeeze=False
    )

    for ax in axes.flat[len(plot_columns) :]:
        ax.axis("off")

    fig.suptitle("Metadata")
    handles = {}
    participant_columns = set(participant_columns or [])

    for ax, (title, mapping) in zip(
        axes.flat[: len(plot_columns)], plot_columns.items(), strict=True
    ):
        positions = np.arange(len(mapping))
        series = []

        if rows and any(key in participant_columns for key in mapping.values()):
            series.append(("Participant", rows[0], True, "#34495e"))

        series.extend(
            (label, row, False, plt.get_cmap("tab10")(index % 10))
            for index, (row, label) in enumerate(zip(rows, labels, strict=True))
        )

        for label, row, is_participant, color in series:
            values = []

            for key in mapping.values():
                value = (
                    row.get(key)
                    if (key in participant_columns) == is_participant
                    else None
                )
                try:
                    value = (
                        float(value)
                        if value is not None and not isinstance(value, bool)
                        else np.nan
                    )
                except (TypeError, ValueError):
                    value = np.nan

                values.append(value if np.isfinite(value) else np.nan)

            if np.isfinite(values).any():
                (line,) = ax.plot(
                    positions,
                    values,
                    marker="o",
                    color=color,
                    label=label,
                )
                handles.setdefault(label, line)

        if not ax.lines:
            ax.text(0.5, 0.5, "No data available", transform=ax.transAxes, ha="center")

        ax.set_title(title)
        ax.set_xticks(positions, list(mapping))
        ax.grid(True)

        _include_zero_on_y_axis(ax)

    if handles:
        fig.legend(
            list(handles.values()),
            list(handles),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.95),
            fontsize="small",
            ncol=3,
        )
    _set_metric_plot_layout(fig)
    return fig


def _write_report(
    output_path: Path,
    entries: list[ReportEntry],
    reference_match_keys: dict[str, str] | None = None,
    table_by_path: dict[Path, Path] | None = None,
    participant_table_columns: list[str] | None = None,
    plot_by_path: dict[Path, Path] | None = None,
    plot_columns: dict[str, dict[str, str]] | None = None,
    participant_plot_columns: list[str] | None = None,
):
    """Write paginated image pages and shared canal plots."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        suffix=".pdf", dir=output_path.parent, delete=False
    ) as temp:
        temporary = Path(temp.name)

    try:
        canals = []
        for entry in entries:
            with open(entry.canal_metrics, encoding="utf-8") as f:
                canals.append(json.load(f))

        subject_id = extract_entities_from_path(entries[0].image).get(
            "participant_id", entries[0].image.name
        )

        with PdfPages(temporary) as pdf:

            def add_fig(fig):
                try:
                    pdf.savefig(fig, dpi=REPORT_IMAGE_DPI)
                finally:
                    plt.close(fig)

            comparison_labels = _comparison_labels([entry.image for entry in entries])
            table_rows = None
            if table_by_path is not None:
                table_rows = []
                for entry in entries:
                    with open(table_by_path[entry.image], encoding="utf-8") as f:
                        row = json.load(f)
                    table_rows.append(row)
            add_fig(
                _report_table_page(
                    subject_id,
                    comparison_labels[:5],
                    table_rows[:5] if table_rows is not None else None,
                    participant_table_columns,
                )
            )
            if table_rows and any(
                key not in (participant_table_columns or []) for key in table_rows[0]
            ):
                for start in range(5, len(entries), 5):
                    add_fig(
                        _report_table_page(
                            subject_id,
                            comparison_labels[start : start + 5],
                            table_rows[start : start + 5],
                            participant_table_columns,
                            show_heading=False,
                        )
                    )
            pages = [
                (False, start, start + 5) for start in range(0, len(entries), 5)
            ] + [(True, start, start + 5) for start in range(0, len(entries), 5)]
            for straightened, start, end in pages:
                add_fig(
                    _grouped_image_page(
                        entries[start:end],
                        subject_id,
                        labels=comparison_labels[start:end],
                        show_heading=False,
                        straightened=straightened,
                    )
                )

            add_fig(_canal_page(canals, comparison_labels))

            if plot_by_path is not None and plot_columns:
                plot_rows = []
                for entry in entries:
                    with open(plot_by_path[entry.image], encoding="utf-8") as f:
                        plot_rows.append(json.load(f))
                plots = list(plot_columns.items())
                for start in range(0, len(plots), METADATA_PLOTS_PER_PAGE):
                    add_fig(
                        _metadata_plot_page(
                            dict(plots[start : start + METADATA_PLOTS_PER_PAGE]),
                            plot_rows,
                            comparison_labels,
                            participant_plot_columns,
                        )
                    )

            add_fig(
                _relative_canal_page(
                    canals,
                    comparison_labels,
                    [entry.image for entry in entries],
                    reference_match_keys,
                )
            )

        Path.replace(temporary, output_path)

    finally:
        temporary.unlink(missing_ok=True)
