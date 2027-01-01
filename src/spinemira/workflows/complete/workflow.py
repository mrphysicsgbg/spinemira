"""A composed Pydra workflow for spine analysis."""

from importlib.metadata import version
import math
from pathlib import Path

from fileformats.application import Json
from fileformats.core import FileSet
from fileformats.medimage import NiftiGz
from pydra.compose import python, workflow
import SimpleITK as sitk
import numpy as np

import spinemira
from spinemira.core.segmentation.labels import TotalSpineSegLabels
from spinemira.io.mids import extract_entities_from_path, resolve_derivative
from spinemira.tasks.mids import (
    index,
    initialize_derivative,
    query_mids,
    _select_main_path,
)
from spinemira.workflows.straighten.workflow import straighten_image_workflow
from spinemira.workflows.segmentation.sct_canal.workflow import (
    segment_image_workflow as segment_canal_workflow,
)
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
from spinemira.workflows.metrics.collect.workflow import (
    collect_metrics_workflow,
    index_after_dependencies,
    process_single_entry as collect_metrics_single_entry,
    raw_cache_keys,
)
from spinemira.tasks.mids import default_participants_file
from spinemira.workflows.complete.report import create_grouped_reports
from spinemira.workflows.utils import make_error_tolerant_workflow_task

SCALE_NORMALIZATION_LABEL = TotalSpineSegLabels.SPINAL_CANAL.value
CENTERLINE_AND_CANAL_METRICS_LABELS = TotalSpineSegLabels.SPINAL_CANAL.value

# Ordered from superior to inferior; L5–S1 is the zero coordinate.
DISC_LABELS = {
    "DISC_C2_C3": TotalSpineSegLabels.DISC_C2_C3.value,
    "DISC_C3_C4": TotalSpineSegLabels.DISC_C3_C4.value,
    "DISC_C4_C5": TotalSpineSegLabels.DISC_C4_C5.value,
    "DISC_C5_C6": TotalSpineSegLabels.DISC_C5_C6.value,
    "DISC_C6_C7": TotalSpineSegLabels.DISC_C6_C7.value,
    "DISC_C7_T1": TotalSpineSegLabels.DISC_C7_T1.value,
    "DISC_T1_T2": TotalSpineSegLabels.DISC_T1_T2.value,
    "DISC_T2_T3": TotalSpineSegLabels.DISC_T2_T3.value,
    "DISC_T3_T4": TotalSpineSegLabels.DISC_T3_T4.value,
    "DISC_T4_T5": TotalSpineSegLabels.DISC_T4_T5.value,
    "DISC_T5_T6": TotalSpineSegLabels.DISC_T5_T6.value,
    "DISC_T6_T7": TotalSpineSegLabels.DISC_T6_T7.value,
    "DISC_T7_T8": TotalSpineSegLabels.DISC_T7_T8.value,
    "DISC_T8_T9": TotalSpineSegLabels.DISC_T8_T9.value,
    "DISC_T9_T10": TotalSpineSegLabels.DISC_T9_T10.value,
    "DISC_T10_T11": TotalSpineSegLabels.DISC_T10_T11.value,
    "DISC_T11_T12": TotalSpineSegLabels.DISC_T11_T12.value,
    "DISC_T12_L1": TotalSpineSegLabels.DISC_T12_L1.value,
    "DISC_L1_L2": TotalSpineSegLabels.DISC_L1_L2.value,
    "DISC_L2_L3": TotalSpineSegLabels.DISC_L2_L3.value,
    "DISC_L3_L4": TotalSpineSegLabels.DISC_L3_L4.value,
    "DISC_L4_L5": TotalSpineSegLabels.DISC_L4_L5.value,
    "DISC_L5_S": TotalSpineSegLabels.DISC_L5_S.value,
}


def disc_level_coordinates(spacing_mm: float) -> dict[str, float]:
    """Generate physical disc coordinates from the configured spacing."""
    if (
        isinstance(spacing_mm, bool)
        or not isinstance(spacing_mm, (int, float))
        or not math.isfinite(spacing_mm)
        or spacing_mm <= 0
    ):
        raise ValueError(
            "straightening.disc_spacing_mm must be a positive finite number"
        )
    return {
        name: index * spacing_mm
        for index, name in enumerate(reversed(list(DISC_LABELS)))
    }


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
        "segmentation",
        "canal_seg",
        "straight_image",
        "straight_seg",
        "normalized",
        "disc",
        "canal_metrics",
        "report",
        "reference_images",
        "reference_label_maps",
    ]
)
def output_paths(
    images: list[FileSet],
    weights: list[str],
    segmentation_dir: Path,
    canal_dir: Path,
    straight_dir: Path,
    normalized_dir: Path,
    scale_normalized_dir: Path,
    disc_dir: Path,
    canal_metrics_dir: Path,
    report_dir: Path,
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
        dest(segmentation_dir, "dseg"),
        dest(canal_dir, "dseg"),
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
        dest(report_dir, extension="pdf"),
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


@python.define(
    outputs=[
        "paths",
        "images",
        "segmentations",
        "straight_images",
        "straight_segmentations",
        "canal_metrics",
    ]
)
def single_report_inputs(
    image: FileSet,
    segmentation: NiftiGz,
    straight_image: NiftiGz,
    straight_segmentation: NiftiGz,
    canal_metrics: Json,
):
    """Adapt one processed image to the grouped report task."""
    return (
        [_select_main_path(image)],
        [image],
        [segmentation],
        [straight_image],
        [straight_segmentation],
        [canal_metrics],
    )


@python.define(outputs=["file"])
def single_report_output(files: list[FileSet]) -> FileSet:
    if len(files) != 1:
        raise ValueError("Expected exactly one single-image report")
    return files[0]


@python.define(outputs=["label_map"])
def replace_canal_labels(segmentation: NiftiGz, canal: NiftiGz) -> NiftiGz:
    """Replace TotalSpineSeg cord and canal with the binary SCT canal mask."""
    segmentation_image = sitk.ReadImage(str(segmentation.fspath))
    canal_image = sitk.ReadImage(str(canal.fspath))
    if not canal_image.IsSameImageGeometryAs(segmentation_image):
        canal_image = sitk.Resample(
            canal_image,
            segmentation_image,
            sitk.Transform(),
            sitk.sitkNearestNeighbor,
            0,
            canal_image.GetPixelID(),
        )
    values = sitk.GetArrayFromImage(segmentation_image)
    values[
        np.isin(
            values,
            [
                TotalSpineSegLabels.SPINAL_CORD.value,
                TotalSpineSegLabels.SPINAL_CANAL.value,
            ],
        )
    ] = 0
    values[sitk.GetArrayViewFromImage(canal_image) != 0] = (
        TotalSpineSegLabels.SPINAL_CANAL.value
    )
    result = sitk.GetImageFromArray(values)
    result.CopyInformation(segmentation_image)
    path = Path.cwd() / "combined_segmentation.nii.gz"
    sitk.WriteImage(result, str(path))
    return NiftiGz(path)


@workflow.define(
    outputs=[
        "disc",
        "canal",
        "straight_image",
        "straight_seg",
        "normalized",
        "report",
        "segmentation",
    ]
)
def complete_single_image_workflow(
    image: FileSet,
    segmentation_path: Path,
    straight_image_path: Path,
    straight_seg_path: Path,
    normalized_path: Path,
    disc_path: Path,
    canal_metrics_path: Path,
    data_dir: Path,
    reference_image: NiftiGz | None,
    reference_label_map: NiftiGz | None,
    segmentation_label_intervals: list[list[int]],
    straightening_options: dict,
    histogram_options: dict,
    disc_metrics_options: dict,
    canal_seg_path: Path,
    report_path: Path,
    scale_options: dict | None = None,
    device: str = "cpu",
    totalspineseg_executable: str = "totalspineseg",
    sct_deepseg_executable: str = "sct_deepseg",
    overwrite: bool = False,
    extreme_level_trim: float = 0.0,
    generate_report: bool = True,
):
    """Compose the processing workflows for one image."""
    segmentation = workflow.add(
        totalspineseg_workflow(
            image=image,
            output_label_map=segmentation_path,
            data_dir=data_dir,
            device=device,
            executable=totalspineseg_executable,
            overwrite=overwrite,
        ),
        name="totalspineseg",
    )
    canal_seg = workflow.add(
        segment_canal_workflow(
            image=image,
            output_label_map=canal_seg_path,
            executable=sct_deepseg_executable,
            overwrite=overwrite,
        ),
        name="sct_canal",
    )
    combined = workflow.add(
        replace_canal_labels(
            segmentation=segmentation.label_map, canal=canal_seg.label_map
        ),
        name="replace_canal_labels",
    )
    straightening_options = dict(straightening_options)
    level_coordinates = disc_level_coordinates(
        straightening_options.pop("disc_spacing_mm", None)
    )
    straight = workflow.add(
        straighten_image_workflow(
            image=image,
            label_map=combined.label_map,
            spinal_canal_label=CENTERLINE_AND_CANAL_METRICS_LABELS,
            level_coordinates={
                DISC_LABELS[name]: z for name, z in level_coordinates.items()
            },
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
            "label": SCALE_NORMALIZATION_LABEL,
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
            disc_labels=DISC_LABELS,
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
            canal_label=CENTERLINE_AND_CANAL_METRICS_LABELS,
            level_coordinates=level_coordinates,
            extreme_level_trim=extreme_level_trim,
            overwrite=overwrite,
        ),
        name="canal_metrics",
    )
    report_file = None
    if generate_report:
        inputs = workflow.add(
            single_report_inputs(
                image=image,
                segmentation=segmentation.label_map,
                straight_image=straight.image,
                straight_segmentation=straight.label_map,
                canal_metrics=canal_metrics.file,
            ),
            name="single_report_inputs",
        )
        report = workflow.add(
            create_grouped_reports(
                image_paths=inputs.paths,
                images=inputs.images,
                segmentations=inputs.segmentations,
                straight_images=inputs.straight_images,
                straight_segmentations=inputs.straight_segmentations,
                canal_metrics=inputs.canal_metrics,
                output_directory=report_path.parent,
                output_file=report_path,
                overwrite=overwrite,
            ),
            name="report",
        )
        selected = workflow.add(
            single_report_output(files=report.files), name="single_report_output"
        )
        report_file = selected.file
    return (
        disc.file,
        canal_metrics.file,
        straight.image,
        straight.label_map,
        normalized_file,
        report_file,
        segmentation.label_map,
    )


process_image_safely = make_error_tolerant_workflow_task(complete_single_image_workflow)


@python.define(
    outputs={
        "paths": list[Path],
        "disc": list[Json],
        "canal": list[Json],
        "straight_image": list[NiftiGz],
        "straight_seg": list[NiftiGz],
        "normalized": list[FileSet],
        "segmentation": list[NiftiGz],
        "indices": list[int],
    }
)
def successful_images(images: list[FileSet], results: list[dict]):
    """Collect successful outputs and their corresponding image paths."""
    selected = [
        (i, image, result)
        for i, (image, result) in enumerate(zip(images, results, strict=True))
        if result
    ]
    names = (
        "disc",
        "canal",
        "straight_image",
        "straight_seg",
        "normalized",
        "segmentation",
    )
    return (
        [_select_main_path(image) for _, image, _ in selected],
        *([result[name] for _, _, result in selected] for name in names),
        [i for i, _, _ in selected],
    )


@python.define(outputs=["files"])
def select_report_data(files: list[Json], indices: list[int]) -> list[Json]:
    return [files[i] for i in indices]


@workflow.define(
    outputs=[
        "metrics",
        "disc_metrics",
        "canal_metrics",
        "straight_images",
        "straight_segmentations",
        "normalized",
        "reports",
    ]
)
def complete_dataset_workflow(
    dataset_root: Path,
    image_query: str,
    totalspineseg_data_dir: Path,
    columns: dict[str, str],
    segmentation_label_intervals: list[list[int]],
    straightening_options: dict,
    histogram_options: dict,
    disc_metrics_options: dict,
    references: dict[str, dict[str, str]] | None = None,
    scale_options: dict | None = None,
    collection_raw_query: str = '`source` == "raw"',
    collection_derivative_queries: dict[str, str] | None = None,
    device: str = "cpu",
    totalspineseg_executable: str = "totalspineseg",
    sct_deepseg_executable: str = "sct_deepseg",
    overwrite: bool = False,
    extreme_level_trim: float = 0.0,
    report_group_keys: list[str] | None = None,
    report_sort_order: dict[str, list[str]] | None = None,
    report_reference_match_keys: dict[str, str] | None = None,
    report_table_columns: dict[str, str] | None = None,
    report_plot_mappings: dict[str, dict[str, str]] | None = None,
):
    """Run all processing and collection as one connected Pydra graph."""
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

    segmentation_dir = initialize("totalspineseg")
    canal_dir = initialize("sct_canal")
    straight_dir = initialize("straightened")
    normalized_dir = initialize("histogram_normalized")
    scale_normalized_dir = initialize("scale_normalized")
    disc_dir = initialize("disc_metrics")
    canal_metrics_dir = initialize("canal_metrics")
    collected_dir = initialize("collected_metrics")
    report_dir = initialize("reports")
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
            segmentation_dir=segmentation_dir.path,
            canal_dir=canal_dir.path,
            straight_dir=straight_dir.path,
            normalized_dir=normalized_dir.path,
            scale_normalized_dir=scale_normalized_dir.path,
            disc_dir=disc_dir.path,
            canal_metrics_dir=canal_metrics_dir.path,
            report_dir=report_dir.path,
            references=references,
        ),
        name="output_paths",
    )
    processed = workflow.add(
        process_image_safely(
            data_dir=totalspineseg_data_dir,
            segmentation_label_intervals=segmentation_label_intervals,
            straightening_options=straightening_options,
            histogram_options=histogram_options,
            scale_options=scale_options,
            disc_metrics_options=disc_metrics_options,
            extreme_level_trim=extreme_level_trim,
            device=device,
            totalspineseg_executable=totalspineseg_executable,
            sct_deepseg_executable=sct_deepseg_executable,
            overwrite=overwrite,
            generate_report=False,
        )
        .split(
            (
                "image",
                "failure_context",
                "reference_image",
                "reference_label_map",
                "segmentation_path",
                "canal_seg_path",
                "straight_image_path",
                "straight_seg_path",
                "normalized_path",
                "disc_path",
                "canal_metrics_path",
                "report_path",
            ),
            image=images.files,
            failure_context=input_paths.paths,
            reference_image=paths.reference_images,
            reference_label_map=paths.reference_label_maps,
            segmentation_path=paths.segmentation,
            canal_seg_path=paths.canal_seg,
            straight_image_path=paths.straight_image,
            straight_seg_path=paths.straight_seg,
            normalized_path=paths.normalized,
            disc_path=paths.disc,
            canal_metrics_path=paths.canal_metrics,
            report_path=paths.report,
        )
        .combine("image"),
        name="process_images",
    )

    successful = workflow.add(
        successful_images(images=images.files, results=processed.result),
        name="successful_images",
    )
    dependencies = workflow.add(
        metric_dependencies(disc=successful.disc, canal=successful.canal),
        name="metric_dependencies",
    )

    queries = (
        collection_derivative_queries
        if collection_derivative_queries is not None
        else {
            "disc_metrics": '`pipeline` == "disc_metrics"',
            "canal_metrics": '`pipeline` == "canal_metrics"',
        }
    )

    table_files = None
    plot_columns = {
        title: {
            index: f"plot_{plot_index}_{index_index}"
            for index_index, index in enumerate(mapping)
        }
        for plot_index, (title, mapping) in enumerate(
            (report_plot_mappings or {}).items()
        )
    }
    plot_collection_columns = {
        plot_columns[title][index]: pointer
        for title, mapping in (report_plot_mappings or {}).items()
        for index, pointer in mapping.items()
    }
    plot_files = None
    if report_table_columns or plot_collection_columns:
        table_index = workflow.add(
            index_after_dependencies(
                dataset_root=dataset_root, dependencies=dependencies.files
            ),
            name="report_table_index",
        )
        participants = workflow.add(
            default_participants_file(dataset_root=dataset_root),
            name="report_table_participants",
        )
        table_keys = workflow.add(
            raw_cache_keys(files=images.files), name="report_table_keys"
        )

        def collect_report_data(columns, name):
            return workflow.add(
                collect_metrics_single_entry(
                    dataset_root=dataset_root,
                    participants=participants.file,
                    derivative_queries=queries,
                    columns=columns,
                    mids_index=table_index.file,
                    allow_missing=True,
                )
                .split(("raw", "raw_key"), raw=images.files, raw_key=table_keys.keys)
                .combine("raw"),
                name=name,
            ).json

        if report_table_columns:
            table_files = collect_report_data(
                report_table_columns, "report_table_entries"
            )
        if plot_collection_columns:
            plot_files = collect_report_data(
                plot_collection_columns, "report_plot_entries"
            )

    if table_files is not None:
        table_files = workflow.add(
            select_report_data(files=table_files, indices=successful.indices),
            name="select_report_table_data",
        ).files
    if plot_files is not None:
        plot_files = workflow.add(
            select_report_data(files=plot_files, indices=successful.indices),
            name="select_report_plot_data",
        ).files

    reports = workflow.add(
        create_grouped_reports(
            image_paths=successful.paths,
            segmentations=successful.segmentation,
            straight_images=successful.straight_image,
            straight_segmentations=successful.straight_seg,
            canal_metrics=successful.canal,
            output_directory=report_dir.path,
            group_keys=report_group_keys
            if report_group_keys is not None
            else ["sub", "suffix"],
            sort_order=report_sort_order,
            reference_match_keys=report_reference_match_keys,
            table_data=table_files,
            plot_data=plot_files,
            plot_columns=plot_columns,
            participant_plot_columns=[
                name
                for name, pointer in plot_collection_columns.items()
                if pointer == "/participant" or pointer.startswith("/participant/")
            ],
            participant_table_columns=[
                name
                for name, pointer in (report_table_columns or {}).items()
                if pointer == "/participant" or pointer.startswith("/participant/")
            ],
        ),
        name="group_reports",
    )

    destination = workflow.add(
        collection_path(directory=collected_dir.path), name="collection_path"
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
        successful.disc,
        successful.canal,
        successful.straight_image,
        successful.straight_seg,
        successful.normalized,
        reports.files,
    )


@python.define(outputs=["path"])
def collection_path(directory: Path) -> Path:
    return directory / "metrics.csv"
