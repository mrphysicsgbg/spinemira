"""A composed Pydra workflow for spine analysis."""

from importlib.metadata import version
from pathlib import Path

import numpy as np
from fileformats.application import Json
from fileformats.core import FileSet
from fileformats.medimage import NiftiGz
from pydra.compose import python, workflow

import spinemira
from spinemira.io.mids import extract_entities_from_path, resolve_derivative
from spinemira.tasks.mids import (
    index,
    initialize_derivative,
    query_mids,
    _select_main_path,
)
from spinemira.workflows.straighten.workflow import straighten_image_workflow
from spinemira.workflows.segmentation.totalspineseg.workflow import (
    totalspineseg_workflow,
)
from spinemira.workflows.normalization.histogram.workflow import (
    multiple_regions_histogram_matching_single_image_workflow,
)
from spinemira.workflows.normalization.scale.workflow import (
    scale_normalize_single_image_workflow,
)
from spinemira.workflows.metrics.discs.workflow import (
    calc_disc_metrics_single_image_workflow,
)
from spinemira.workflows.metrics.canal.workflow import (
    calc_canal_metrics_single_image_workflow,
)
from spinemira.workflows.metrics.collect.workflow import collect_metrics_workflow


@python.define(outputs=["weight"])
def get_image_weight(image_path: Path) -> str:
    entities = extract_entities_from_path(image_path)
    return entities["suffix"]


@python.define(outputs=["paths"])
def image_input_paths(images: list[FileSet]) -> list[Path]:
    """Preserve input path identity when image contents are identical."""
    return [_select_main_path(image) for image in images]


@python.define(
    outputs=[
        "spine",
        "straight_image",
        "straight_seg",
        "normalized",
        "disc",
        "canal_metrics",
        "reference_images",
        "reference_label_maps",
    ]
)
def output_paths(
    images: list[FileSet],
    weights: list[str],
    spine_dir: Path,
    straight_dir: Path,
    normalized_dir: Path,
    scale_normalized_dir: Path,
    disc_dir: Path,
    canal_metrics_dir: Path,
    references: dict[str, dict[str, str]],
):
    """Validate the selection and resolve all destinations in one task."""
    if not images:
        raise ValueError("image_query matched no images")
    paths = [_select_main_path(image) for image in images]
    for path, weight in zip(paths, weights, strict=True):
        if "derivatives" in path.parts:
            raise ValueError("image_query must select only raw images")
        ref = references.get(weight)
        if ref is not None and (
            not isinstance(ref, dict)
            or not ref.get("image")
            or not ref.get("label_map")
        ):
            raise ValueError(
                f"Reference for {weight!r} must include image and label_map"
            )

    def dest(directory, suffix=None, extension=None):
        return [
            resolve_derivative(
                p, derivative_folder=directory, suffix=suffix, extension=extension
            )
            for p in paths
        ]

    return (
        dest(spine_dir, "dseg"),
        dest(straight_dir),
        dest(straight_dir, "dseg"),
        [
            resolve_derivative(
                p,
                derivative_folder=normalized_dir
                if references.get(weight) is not None
                else scale_normalized_dir,
            )
            for p, weight in zip(paths, weights, strict=True)
        ],
        dest(disc_dir, extension="json"),
        dest(canal_metrics_dir, "dseg", "json"),
        [
            NiftiGz(ref["image"])
            if (ref := references.get(weight)) is not None
            else None
            for weight in weights
        ],
        [
            NiftiGz(ref["label_map"])
            if (ref := references.get(weight)) is not None
            else None
            for weight in weights
        ],
    )


@python.define(outputs=["files"])
def metric_dependencies(disc: list[Json], canal: list[Json]) -> list[FileSet]:
    """Delay dataset collection until all new metrics have been published."""
    return [*disc, *canal]


@workflow.define(
    outputs=[
        "disc",
        "canal",
        "straight_image",
        "straight_seg",
        "normalized",
    ]
)
def complete_single_image_workflow(
    image: FileSet,
    spine_path: Path,
    straight_image_path: Path,
    straight_seg_path: Path,
    normalized_path: Path,
    disc_path: Path,
    canal_metrics_path: Path,
    data_dir: Path,
    reference_image: NiftiGz | None,
    reference_label_map: NiftiGz | None,
    level_coordinates: dict[int, float],
    totalspineseg_canal_label: int,
    totalspineseg_canal_labels: list[int],
    segmentation_label_intervals: list[list[int]],
    disc_labels: dict[str, int],
    straightening_options: dict,
    histogram_options: dict,
    disc_metrics_options: dict,
    scale_options: dict | None = None,
    device: str = "cpu",
    totalspineseg_executable: str = "totalspineseg",
    overwrite: bool = False,
):
    """Compose the processing workflows for one image."""
    spine = workflow.add(
        totalspineseg_workflow(
            image=image,
            output_label_map=spine_path,
            data_dir=data_dir,
            device=device,
            executable=totalspineseg_executable,
            overwrite=overwrite,
        ),
        name="totalspineseg",
    )
    straight = workflow.add(
        straighten_image_workflow(
            image=image,
            label_map=spine.label_map,
            spinal_canal_label=totalspineseg_canal_labels,
            level_coordinates=level_coordinates,
            **straightening_options,
            output_image_path=straight_image_path,
            output_label_map_path=straight_seg_path,
            overwrite=overwrite,
        ),
        name="straighten",
    )
    if reference_image is not None and reference_label_map is not None:
        normalized = workflow.add(
            multiple_regions_histogram_matching_single_image_workflow(
                image=straight.image,
                label_map=straight.label_map,
                ref_image=reference_image,
                ref_label_map=reference_label_map,
                label_intervals=[
                    tuple(interval) for interval in segmentation_label_intervals
                ],
                **histogram_options,
                output_image=normalized_path,
                overwrite=overwrite,
            ),
            name="normalize_histogram",
        )
        normalized_file = normalized.file
    elif reference_image is None and reference_label_map is None:
        options = {
            "label": totalspineseg_canal_label,
            "nbins": 1024,
            "rescale_to_positive": False,
        }
        options.update(scale_options or {})
        normalized = workflow.add(
            scale_normalize_single_image_workflow(
                image=straight.image,
                label_map=straight.label_map,
                output_image=normalized_path,
                overwrite=overwrite,
                **options,
            ),
            name="normalize_scale",
        )
        normalized_file = normalized.out
    else:
        raise ValueError(
            "Both histogram reference image and label map must be provided"
        )
    disc_options = dict(disc_metrics_options)
    for key in ("split_direction", "split_plane_normal"):
        if key in disc_options:
            disc_options[key] = tuple(disc_options[key])
    disc = workflow.add(
        calc_disc_metrics_single_image_workflow(
            image=normalized_file,
            label_map=straight.label_map,
            disc_labels=disc_labels,
            output_json=disc_path,
            **disc_options,
            overwrite=overwrite,
        ),
        name="disc_metrics",
    )
    canal_metrics = workflow.add(
        calc_canal_metrics_single_image_workflow(
            label_map=straight.label_map,
            output_json=canal_metrics_path,
            canal_label=totalspineseg_canal_labels,
            overwrite=overwrite,
        ),
        name="canal_metrics",
    )
    return (
        disc.file,
        canal_metrics.file,
        straight.image,
        straight.label_map,
        normalized_file,
    )


def parse_disc_labels(
    disc_labels: dict[str, dict[str, int | float]],
) -> tuple[dict[str, int], dict[int, float]]:
    """Split named disc configuration into labels and physical z coordinates."""
    labels = {}
    coordinates = {}
    for name, entry in disc_labels.items():
        if (
            not isinstance(entry, dict)
            or "label" not in entry
            or "z_coordinate" not in entry
        ):
            raise ValueError(f"Disc {name!r} must have label and z_coordinate fields")
        label = entry["label"]
        coordinate = entry["z_coordinate"]
        if isinstance(label, bool) or not isinstance(label, int) or label <= 0:
            raise ValueError(f"Disc {name!r} label must be a positive integer")
        if (
            isinstance(coordinate, bool)
            or not isinstance(coordinate, (int, float))
            or not np.isfinite(coordinate)
        ):
            raise ValueError(f"Disc {name!r} z_coordinate must be a finite number")
        if label in coordinates:
            raise ValueError(f"Disc label {label} is configured more than once")
        labels[name] = label
        coordinates[label] = float(coordinate)
    if len(coordinates) < 2:
        raise ValueError("disc_labels must contain at least two disc levels")
    if len(set(coordinates.values())) != len(coordinates):
        raise ValueError("Disc z coordinates must be distinct")
    return labels, coordinates


@workflow.define(
    outputs=[
        "metrics",
        "disc_metrics",
        "canal_metrics",
        "straight_images",
        "straight_segmentations",
        "normalized",
    ]
)
def complete_dataset_workflow(
    dataset_root: Path,
    image_query: str,
    totalspineseg_data_dir: Path,
    columns: dict[str, str],
    totalspineseg_canal_label: int,
    totalspineseg_canal_labels: list[int],
    segmentation_label_intervals: list[list[int]],
    disc_labels: dict[str, dict[str, int | float]],
    straightening_options: dict,
    histogram_options: dict,
    disc_metrics_options: dict,
    references: dict[str, dict[str, str]] | None = None,
    scale_options: dict | None = None,
    collection_raw_query: str = '`source` == "raw"',
    collection_derivative_queries: dict[str, str] | None = None,
    device: str = "cpu",
    totalspineseg_executable: str = "totalspineseg",
    overwrite: bool = False,
):
    """Run all processing and collection as one connected Pydra graph."""
    metric_disc_labels, level_coordinates = parse_disc_labels(disc_labels)
    references = references or {}
    mids = workflow.add(
        index(dataset_root=dataset_root, include_derivative=True), name="index"
    )
    images = workflow.add(
        query_mids(dataset_root=dataset_root, query=image_query, mids_index=mids.file),
        name="images",
    )

    def initialize(name):
        return workflow.add(
            initialize_derivative(
                dataset_root=dataset_root,
                derivative_name=name,
                pipeline_name=f"{name} - spinemira",
                pipeline_version=version(spinemira.__package__),
            ),
            name=f"initialize_{name}",
        )

    spine_dir = initialize("totalspineseg")
    straight_dir = initialize("straightened")
    normalized_dir = initialize("histogram_normalized")
    scale_normalized_dir = initialize("scale_normalized")
    disc_dir = initialize("disc_metrics")
    canal_metrics_dir = initialize("canal_metrics")
    collected_dir = initialize("collected_metrics")
    input_paths = workflow.add(
        image_input_paths(images=images.files), name="image_input_paths"
    )
    weights = workflow.add(
        get_image_weight().split(image_path=input_paths.paths).combine("image_path"),
        name="get_image_weights",
    )
    paths = workflow.add(
        output_paths(
            images=images.files,
            weights=weights.weight,
            spine_dir=spine_dir.path,
            straight_dir=straight_dir.path,
            normalized_dir=normalized_dir.path,
            scale_normalized_dir=scale_normalized_dir.path,
            disc_dir=disc_dir.path,
            canal_metrics_dir=canal_metrics_dir.path,
            references=references,
        ),
        name="output_paths",
    )
    processed = workflow.add(
        complete_single_image_workflow(
            data_dir=totalspineseg_data_dir,
            level_coordinates=level_coordinates,
            totalspineseg_canal_label=totalspineseg_canal_label,
            totalspineseg_canal_labels=totalspineseg_canal_labels,
            segmentation_label_intervals=segmentation_label_intervals,
            disc_labels=metric_disc_labels,
            straightening_options=straightening_options,
            histogram_options=histogram_options,
            scale_options=scale_options,
            disc_metrics_options=disc_metrics_options,
            device=device,
            totalspineseg_executable=totalspineseg_executable,
            overwrite=overwrite,
        )
        .split(
            (
                "image",
                "reference_image",
                "reference_label_map",
                "spine_path",
                "straight_image_path",
                "straight_seg_path",
                "normalized_path",
                "disc_path",
                "canal_metrics_path",
            ),
            image=images.files,
            reference_image=paths.reference_images,
            reference_label_map=paths.reference_label_maps,
            spine_path=paths.spine,
            straight_image_path=paths.straight_image,
            straight_seg_path=paths.straight_seg,
            normalized_path=paths.normalized,
            disc_path=paths.disc,
            canal_metrics_path=paths.canal_metrics,
        )
        .combine("image"),
        name="process_images",
    )
    dependencies = workflow.add(
        metric_dependencies(disc=processed.disc, canal=processed.canal),
        name="metric_dependencies",
    )
    destination = workflow.add(
        collection_path(directory=collected_dir.path), name="collection_path"
    )
    queries = (
        collection_derivative_queries
        if collection_derivative_queries is not None
        else {
            "disc_metrics": '`pipeline` == "disc_metrics"',
            "canal_metrics": '`pipeline` == "canal_metrics"',
        }
    )
    collected = workflow.add(
        collect_metrics_workflow(
            dataset_root=dataset_root,
            raw_query=collection_raw_query,
            derivative_queries=queries,
            columns=columns,
            output_file=destination.path,
            dependencies=dependencies.files,
            allow_missing=True,
            overwrite=True,
        ),
        name="collect_metrics",
    )
    return (
        collected.out,
        processed.disc,
        processed.canal,
        processed.straight_image,
        processed.straight_seg,
        processed.normalized,
    )


@python.define(outputs=["path"])
def collection_path(directory: Path) -> Path:
    return directory / "metrics.csv"
