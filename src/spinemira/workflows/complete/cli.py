from pathlib import Path

from spinemira.core.logging import setup_logging
from spinemira.pipelines.config import with_cli_config

from fileformats.core import FileSet
from fileformats.medimage import NiftiGz

from spinemira.io.mids import extract_entities_from_path, get_stem
from spinemira.workflows.complete.workflow import (
    complete_dataset_workflow,
    complete_single_image_workflow,
)
from spinemira.io.mids import FILE_NAME_ENTITY_KEYS


@with_cli_config()
def run(
    segmentation: dict,
    straightening: dict,
    normalization: dict,
    disc_metrics: dict,
    collect_metrics: dict | None = None,
    report: dict | None = None,
    dataset_root: Path | None = None,
    image_query: str | None = None,
    image: Path | None = None,
    output_directory: Path | None = None,
    device: str | None = None,
    totalspineseg_executable: str | None = None,
    sct_deepseg_executable: str | None = None,
    totalspineseg_data_dir: Path | None = None,
    overwrite: bool = False,
    worker: str = "debug",
    rerun: bool = False,
    extreme_level_trim: float = 0.0,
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

    if report is not None and not isinstance(report, dict):
        raise ValueError("report must be a mapping")

    if report is not None and set(report) - {
        "group_keys",
        "sort_order",
        "reference_match_keys",
        "table_columns",
        "plot_mappings",
    }:
        raise ValueError(
            "Unknown report settings: "
            + ", ".join(
                sorted(
                    set(report)
                    - {
                        "group_keys",
                        "sort_order",
                        "reference_match_keys",
                        "table_columns",
                        "plot_mappings",
                    }
                )
            )
        )

    if (
        report is not None
        and "group_keys" in report
        and (
            not isinstance(report["group_keys"], list)
            or not all(isinstance(key, str) for key in report["group_keys"])
        )
    ):
        raise ValueError("report.group_keys must be a list of strings")

    if report is not None and "sort_order" in report:
        order = report["sort_order"]
        if not isinstance(order, dict) or any(
            key not in {*FILE_NAME_ENTITY_KEYS, "suffix"}
            or not isinstance(values, list)
            or not all(isinstance(value, str) for value in values)
            or len(values) != len(set(values))
            for key, values in order.items()
        ):
            raise ValueError(
                "report.sort_order must map filename entity keys to lists of unique strings"
            )

    if report is not None and "reference_match_keys" in report:
        keys = report["reference_match_keys"]
        if not isinstance(keys, dict) or any(
            key not in {*FILE_NAME_ENTITY_KEYS, "suffix"} or not isinstance(value, str)
            for key, value in keys.items()
        ):
            raise ValueError(
                "report.reference_match_keys must map filename entity keys to strings"
            )

    if report is not None and "table_columns" in report:
        columns = report["table_columns"]
        if not isinstance(columns, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in columns.items()
        ):
            raise ValueError(
                "report.table_columns must map column names to JSON pointers"
            )

    if report is not None and "plot_mappings" in report:
        plots = report["plot_mappings"]
        if not isinstance(plots, dict) or any(
            not isinstance(name, str)
            or not isinstance(mapping, dict)
            or not mapping
            or any(
                not isinstance(index, str) or not isinstance(pointer, str)
                for index, pointer in mapping.items()
            )
            for name, mapping in plots.items()
        ):
            raise ValueError(
                "report.plot_mappings must map plot names to nonempty index-to-JSON-pointer mappings (quote numeric indexes)"
            )

    if collect_metrics is not None and not isinstance(collect_metrics, dict):
        raise ValueError("collect_metrics must be a mapping")

    for name, section, allowed in (
        (
            "segmentation",
            segmentation,
            {
                "totalspineseg_data_dir",
                "device",
                "totalspineseg_executable",
                "sct_deepseg_executable",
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
    sct_deepseg_executable = sct_deepseg_executable or segmentation.get(
        "sct_deepseg_executable", "sct_deepseg"
    )
    common = dict(
        totalspineseg_data_dir=Path(data_dir).resolve(),
        references=references,
        scale_options=scale_options,
        segmentation_label_intervals=segmentation_label_intervals,
        straightening_options=straightening_options,
        histogram_options=histogram_options,
        disc_metrics_options=disc_metrics_options,
        extreme_level_trim=extreme_level_trim,
        device=device,
        totalspineseg_executable=totalspineseg_executable,
        sct_deepseg_executable=sct_deepseg_executable,
        overwrite=overwrite,
    )
    if image is not None:
        if (report or {}).get("table_columns"):
            raise ValueError("report.table_columns requires dataset mode")
        if (report or {}).get("plot_mappings"):
            raise ValueError("report.plot_mappings requires dataset mode")
        # Run workflow to process a single image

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
        output_dir = Path(output_directory).resolve()
        stem = get_stem(image_path)

        def destination(suffix, extension="nii.gz"):
            return output_dir / f"{stem}_{suffix}.{extension}"

        wf = complete_single_image_workflow(
            image=FileSet(files),
            segmentation_path=destination("totalspineseg_dseg"),
            canal_seg_path=destination("sct_canal_dseg"),
            straight_image_path=destination("straightened"),
            straight_seg_path=destination("straightened_dseg"),
            normalized_path=destination(
                "normalized" if reference is not None else "scale_normalized"
            ),
            disc_path=destination("disc_metrics", "json"),
            canal_metrics_path=destination("canal_metrics", "json"),
            report_path=destination("report", "pdf"),
            data_dir=Path(data_dir).resolve(),
            reference_image=NiftiGz(reference["image"])
            if reference is not None
            else None,
            reference_label_map=NiftiGz(reference["label_map"])
            if reference is not None
            else None,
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
        )
    else:
        # Run workflow to process dataset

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
            report_group_keys=(report or {}).get("group_keys"),
            report_sort_order=(report or {}).get("sort_order"),
            report_reference_match_keys=(report or {}).get("reference_match_keys"),
            report_table_columns=(report or {}).get("table_columns"),
            report_plot_mappings=(report or {}).get("plot_mappings"),
            **common,
        )
    return wf(worker=worker, rerun=rerun, propagate_rerun=True)


def main():
    setup_logging(filename="complete.log")
    run()
