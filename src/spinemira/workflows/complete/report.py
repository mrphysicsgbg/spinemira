"""A4 report pages for the complete workflow.

Each page builder returns a Matplotlib figure, making it straightforward to add
or replace pages without changing the workflow graph.
"""

import colorsys
import json
from pathlib import Path
import tempfile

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

    groups: dict[tuple[str, ...], list[tuple[Path, Path, Path, Path, Path]]] = {}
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
            (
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
            name = f"{get_stem(entries[0][0])}_report.pdf"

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
            )

        outputs.append(FileSet(destination))

    return outputs


def _sort_report_entries(entries, sort_order):
    """Sort by configured entity priorities, then by path."""
    priorities = {
        key: {value: index for index, value in enumerate(values)}
        for key, values in (sort_order or {}).items()
    }

    def sort_key(entry):
        entities = extract_entities_from_path(entry[0])
        return tuple(
            ranks.get(entities.get(key), len(ranks))
            for key, ranks in priorities.items()
        ) + (str(entry[0]),)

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


def _grouped_image_page(
    entries, subject_id, *, labels=None, show_heading=True, straightened=False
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
        _sagittal(*(entry[2:4] if straightened else entry[:2])) for entry in entries
    ]
    segmentation_labels = sorted(
        {label for _, mask, _ in rows for label in np.unique(mask) if label != 0}
    )

    colors = {
        label: colorsys.hsv_to_rgb(i / len(segmentation_labels), 1.0, 1.0)
        for i, label in enumerate(segmentation_labels)
    }

    if labels is None:
        labels = _comparison_labels([entry[0] for entry in entries])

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

    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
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

    fig.tight_layout(rect=(0, 0.03, 1, 0.92))

    return fig


def _write_report(
    output_path: Path,
    entries: list[tuple[Path, Path, Path, Path, Path]],
    reference_match_keys: dict[str, str] | None = None,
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
            with open(entry[4], encoding="utf-8") as f:
                canals.append(json.load(f))

        subject_id = extract_entities_from_path(entries[0][0]).get(
            "participant_id", entries[0][0].name
        )

        with PdfPages(temporary) as pdf:

            def add_fig(fig):
                try:
                    pdf.savefig(fig, dpi=REPORT_IMAGE_DPI)
                finally:
                    plt.close(fig)

            image_entries = [entry[:4] for entry in entries]
            comparison_labels = _comparison_labels([entry[0] for entry in entries])
            page_ranges = [(0, 4)] + [
                (start, start + 5) for start in range(4, len(image_entries), 5)
            ]
            pages = [(False, start, end) for start, end in page_ranges] + [
                (True, start, start + 5) for start in range(0, len(image_entries), 5)
            ]
            for index, (straightened, start, end) in enumerate(pages):
                add_fig(
                    _grouped_image_page(
                        image_entries[start:end],
                        subject_id,
                        labels=comparison_labels[start:end],
                        show_heading=index == 0,
                        straightened=straightened,
                    )
                )

            add_fig(_canal_page(canals, comparison_labels))

            add_fig(
                _relative_canal_page(
                    canals,
                    comparison_labels,
                    [entry[0] for entry in entries],
                    reference_match_keys,
                )
            )

        Path.replace(temporary, output_path)

    finally:
        temporary.unlink(missing_ok=True)
