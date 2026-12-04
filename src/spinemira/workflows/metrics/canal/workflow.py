import logging
from importlib.metadata import version
from pathlib import Path

from fileformats.application import Json
from fileformats.medimage import NiftiGz
from matplotlib.figure import Figure
from matplotlib.pylab import Axes
from pydra.compose import workflow
from matplotlib import pyplot as plt

import spinemira
from spinemira.core.analysis.canal import SpinalCanalMetrics
from spinemira.tasks.canal import calc_spinal_canal_metrics
from spinemira.tasks.mids import (
    index,
    initialize_derivative,
    publish_derivative,
    query_mids,
    resolve_derivative,
)

logger = logging.getLogger(__name__)


def plot_spinal_canal_metrics(
    metrics: SpinalCanalMetrics,
    figsize: tuple[float, float] = (10, 9),
) -> tuple[Figure, tuple[Axes, Axes, Axes]]:
    """Computed metrics.

    Parameters
    ----------
    metrics : SpinalCanalMetrics
        Measurements returned by the spinal canal metrics calculation. All
        measurement lists must have the same length as ``z_position``. Optional
        ``level_coordinates`` maps disc names to physical z coordinates.
    figsize : tuple[float, float], optional
        Figure size in inches.

    Returns
    -------
    tuple[Figure, tuple[Axes, Axes, Axes]]
        The figure and the area, solidity and width axes, respectively. The caller can
        further customize, display, or save the figure.
    """

    positions = metrics["z_position"]

    fig, (area_ax, shape_ax, width_ax) = plt.subplots(
        3, 1, sharex=True, figsize=figsize
    )

    area_ax.plot(positions, metrics["area"], label="Canal area")
    area_ax.plot(positions, metrics["convex_area"], label="Convex area")
    area_ax.set_ylabel("Area (mm²)")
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


@workflow.define(outputs=["file"])
def calc_canal_metrics_single_image_workflow(
    label_map: NiftiGz,
    output_json: Path,
    canal_label: int | list[int] | None = None,
    overwrite: bool = False,
    level_coordinates: dict[str, float] | None = None,
) -> Json:
    """Calculate and publish spinal canal metrics for one segmentation.

    canal_label selects one or more labels; None includes all nonzero voxels.
    level_coordinates maps disc names to physical z coordinates in millimeters.
    An existing output is reused unless overwrite is True.
    """
    if output_json.exists() and not overwrite:
        logger.info("Output file exists %s. Reusing.", output_json)
        return Json(output_json)

    metrics = workflow.add(
        calc_spinal_canal_metrics(
            label_map=label_map,
            canal_label=canal_label,
            level_coordinates=level_coordinates,
        ),
        name="calc_spinal_canal_metrics",
    )
    published = workflow.add(
        publish_derivative(file=metrics.json, destination=output_json, overwrite=True),
        name="publish_canal_metrics",
    )
    return published.file


@workflow.define(outputs=["file"])
def calc_canal_metrics_dataset_workflow(
    dataset_root: Path,
    label_map_query: str,
    output_derivative_name: str,
    canal_label: int | list[int] | None = None,
    load_sidecars: bool = False,
    overwrite: bool = False,
    level_coordinates: dict[str, float] | None = None,
) -> list[Json]:
    """Calculate canal metrics for segmentations matching a MIDS query.

    The resulting JSON files are saved in the named derivative directory, with
    paths corresponding to the selected segmentations. Set canal_label to select
    one or more labels; otherwise all nonzero voxels are used.
    level_coordinates maps disc names to physical z coordinates in millimeters.
    """
    mids_index = workflow.add(
        index(
            dataset_root=dataset_root,
            include_derivative=True,
            load_sidecars=load_sidecars,
        ),
        name="index_mids",
    )
    derivative = workflow.add(
        initialize_derivative(
            dataset_root=dataset_root,
            derivative_name=output_derivative_name,
            pipeline_name="Spinal canal metrics - spinemira",
            pipeline_version=version(spinemira.__package__),
        ),
        name="initialize_derivative",
    )
    label_maps = workflow.add(
        query_mids(
            dataset_root=dataset_root, query=label_map_query, mids_index=mids_index.file
        ),
        name="query_label_maps",
    )
    destinations = workflow.add(
        resolve_derivative(derivative_folder=derivative.path, extension="json")
        .split(original=label_maps.files)
        .combine("original"),
        name="resolve_destination_paths",
    )
    metrics = workflow.add(
        calc_canal_metrics_single_image_workflow(
            canal_label=canal_label,
            overwrite=overwrite,
            level_coordinates=level_coordinates,
        )
        .split(
            ("label_map", "output_json"),
            label_map=label_maps.files,
            output_json=destinations.path,
        )
        .combine("label_map"),
        name="calc_canal_metrics_single_image_workflow",
    )
    return metrics.file
