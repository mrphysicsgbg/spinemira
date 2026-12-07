import logging

from importlib.metadata import version
from pathlib import Path

from fileformats.application import Json
from fileformats.medimage import NiftiGz
from pydra.compose import workflow

import spinemira
from spinemira.tasks.canal import calc_spinal_canal_metrics
from spinemira.tasks.mids import (
    index,
    initialize_derivative,
    publish_derivative,
    query_mids,
    resolve_derivative,
)

logger = logging.getLogger(__name__)


@workflow.define(outputs=["file"])
def calc_canal_metrics_single_image_workflow(
    label_map: NiftiGz,
    output_json: Path,
    canal_label: int | list[int] | None = None,
    overwrite: bool = False,
    level_coordinates: dict[str, float] | None = None,
    extreme_level_trim: float = 0.0,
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
            extreme_level_trim=extreme_level_trim,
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
    extreme_level_trim: float = 0.0,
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
            extreme_level_trim=extreme_level_trim,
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
