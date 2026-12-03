from pathlib import Path

from spinemira.core.logging import setup_logging
from spinemira.pipelines.config import with_cli_config

from fileformats.core import FileSet
from fileformats.medimage import NiftiGz

from spinemira.io.mids import extract_entities_from_path, get_stem
from spinemira.workflows.complete.workflow import (
    complete_dataset_workflow,
    complete_single_image_workflow,
    parse_disc_labels,
)


@with_cli_config()
def run(
    segmentation: dict,
    disc_labels: dict[str, dict[str, int | float]],
    straightening: dict,
    normalization: dict,
    disc_metrics: dict,
    collect_metrics: dict | None = None,
    dataset_root: Path | None = None,
    image_query: str | None = None,
    image: Path | None = None,
    output_directory: Path | None = None,
    device: str | None = None,
    totalspineseg_executable: str | None = None,
    totalspineseg_data_dir: Path | None = None,
    overwrite: bool = False,
    worker: str = "debug",
    rerun: bool = False,
):
    """Run the complete spine analysis pipeline."""
    for name, section in (
        ("segmentation", segmentation),
        ("straightening", straightening),
        ("normalization", normalization),
        ("disc_metrics", disc_metrics),
    ):
        if not isinstance(section, dict):
            raise ValueError(f"{name} must be a mapping")

    if collect_metrics is not None and not isinstance(collect_metrics, dict):
        raise ValueError("collect_metrics must be a mapping")

    for name, section, allowed in (
        (
            "segmentation",
            segmentation,
            {
                "totalspineseg_data_dir",
                "totalspineseg_canal_label",
                "totalspineseg_canal_labels",
                "device",
                "totalspineseg_executable",
            },
        ),
        (
            "normalization",
            normalization,
            {"segmentation_label_intervals", "references", "scale", "histogram"},
        ),
        (
            "collect_metrics",
            collect_metrics or {},
            {"raw_query", "derivative_queries", "columns"},
        ),
    ):
        unknown = set(section) - allowed
        if unknown:
            raise ValueError(f"Unknown {name} settings: {', '.join(sorted(unknown))}")

    for key in ("references", "scale", "histogram"):
        if normalization.get(key) is not None and not isinstance(
            normalization[key], dict
        ):
            raise ValueError(f"normalization.{key} must be a mapping")

    def required(section, key, name):
        if key not in section or section[key] is None:
            raise ValueError(f"{name}.{key} is required")
        return section[key]

    data_dir = totalspineseg_data_dir or required(
        segmentation, "totalspineseg_data_dir", "segmentation"
    )
    totalspineseg_canal_label = required(
        segmentation, "totalspineseg_canal_label", "segmentation"
    )
    canal_metrics_labels = required(
        segmentation, "totalspineseg_canal_labels", "segmentation"
    )
    if (
        not isinstance(canal_metrics_labels, list)
        or not canal_metrics_labels
        or any(
            isinstance(label, bool) or not isinstance(label, int) or label <= 0
            for label in canal_metrics_labels
        )
    ):
        raise ValueError(
            "segmentation.totalspineseg_canal_labels must be a nonempty list of positive integers"
        )
    segmentation_label_intervals = required(
        normalization, "segmentation_label_intervals", "normalization"
    )
    references = normalization.get("references") or {}
    scale_options = normalization.get("scale") or {}
    histogram_options = normalization.get("histogram") or {}
    straightening_options = straightening
    disc_metrics_options = disc_metrics
    device = device or segmentation.get("device", "cpu")
    totalspineseg_executable = totalspineseg_executable or segmentation.get(
        "totalspineseg_executable", "totalspineseg"
    )
    common = dict(
        totalspineseg_data_dir=Path(data_dir).resolve(),
        references=references,
        scale_options=scale_options,
        totalspineseg_canal_label=totalspineseg_canal_label,
        totalspineseg_canal_labels=canal_metrics_labels,
        segmentation_label_intervals=segmentation_label_intervals,
        disc_labels=disc_labels,
        straightening_options=straightening_options,
        histogram_options=histogram_options,
        disc_metrics_options=disc_metrics_options,
        device=device,
        totalspineseg_executable=totalspineseg_executable,
        overwrite=overwrite,
    )
    if image is not None:
        if output_directory is None:
            raise ValueError("--output-directory is required with --image")
        image_path = Path(image).resolve()
        NiftiGz(image_path)  # Validate the input format and existence.
        sidecar = image_path.with_name(get_stem(image_path) + ".json")
        files = [image_path, sidecar] if sidecar.exists() else [image_path]
        weight = extract_entities_from_path(image_path).get("suffix")
        if weight is None:
            raise ValueError(
                f"Cannot determine image weight from filename {image_path.name!r}"
            )
        reference = (references or {}).get(weight)
        if reference is not None and (
            not isinstance(reference, dict)
            or not reference.get("image")
            or not reference.get("label_map")
        ):
            raise ValueError(
                f"Reference for {weight!r} must include image and label_map"
            )
        metric_disc_labels, level_coordinates = parse_disc_labels(disc_labels)
        output_dir = Path(output_directory).resolve()
        stem = get_stem(image_path)

        def destination(suffix, extension="nii.gz"):
            return output_dir / f"{stem}_{suffix}.{extension}"

        wf = complete_single_image_workflow(
            image=FileSet(files),
            spine_path=destination("totalspineseg_dseg"),
            straight_image_path=destination("straightened"),
            straight_seg_path=destination("straightened_dseg"),
            normalized_path=destination(
                "normalized" if reference is not None else "scale_normalized"
            ),
            disc_path=destination("disc_metrics", "json"),
            canal_metrics_path=destination("canal_metrics", "json"),
            data_dir=Path(data_dir).resolve(),
            reference_image=NiftiGz(reference["image"])
            if reference is not None
            else None,
            reference_label_map=NiftiGz(reference["label_map"])
            if reference is not None
            else None,
            level_coordinates=level_coordinates,
            totalspineseg_canal_label=totalspineseg_canal_label,
            totalspineseg_canal_labels=canal_metrics_labels,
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
    else:
        if output_directory is not None:
            raise ValueError("--output-directory requires --image")
        if dataset_root is None or image_query is None or collect_metrics is None:
            raise ValueError(
                "--dataset-root, --image-query and collect_metrics are required in dataset mode"
            )
        columns = required(collect_metrics, "columns", "collect_metrics")
        collection_raw_query = collect_metrics.get("raw_query", '`source` == "raw"')
        collection_derivative_queries = collect_metrics.get("derivative_queries")
        wf = complete_dataset_workflow(
            dataset_root=Path(dataset_root).resolve(),
            image_query=image_query,
            columns=columns,
            collection_raw_query=collection_raw_query,
            collection_derivative_queries=collection_derivative_queries,
            **common,
        )
    return wf(worker=worker, rerun=rerun, propagate_rerun=True)


def main():
    setup_logging(filename="complete.log")
    run()
