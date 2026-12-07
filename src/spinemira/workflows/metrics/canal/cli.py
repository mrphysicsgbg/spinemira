import json
from pathlib import Path

from spinemira.core.logging import setup_logging
from spinemira.io.mids import extract_entities_from_path
from spinemira.pipelines.config import with_cli_config
from spinemira.workflows.metrics.canal.workflow import (
    calc_canal_metrics_dataset_workflow,
)


def _comparison_labels(paths: list[Path]) -> list[str]:
    """Describe each input by the MIDS entities that vary across files."""
    ignored = {"datatype", "file_extension", "participant_id"}
    entities = [extract_entities_from_path(path) for path in paths]
    keys = list(
        dict.fromkeys(key for entry in entities for key in entry if key not in ignored)
    )
    varying = [key for key in keys if len({entry.get(key) for entry in entities}) > 1]
    labels = [
        ", ".join(
            f"{key}-{entry[key]}" if key in entry else f"{key}-missing"
            for key in varying
        )
        for entry in entities
    ]
    # Files in different directories can share all filename entities. Include
    # their paths only when necessary to distinguish otherwise identical labels.
    duplicates = {label for label in labels if labels.count(label) > 1 or not label}
    labels = [
        str(path) if label in duplicates else label
        for path, label in zip(paths, labels, strict=True)
    ]
    counts: dict[str, int] = {}
    result = []
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
        result.append(label if counts[label] == 1 else f"{label} ({counts[label]})")
    return result


@with_cli_config()
def run_calculate_canal_metrics_dataset_workflow(
    dataset_root: Path | None = None,
    label_map_query: str | None = None,
    output_derivative_name: str | None = None,
    canal_label: int | None = None,
    load_sidecars: bool = False,
    overwrite: bool = False,
    rerun: bool = False,
    worker: str = "debug",
    plot: str | None = None,
    plot_output: Path | None = None,
    plot_relative: bool | None = None,
    plot_per_level: bool = False,
    level_coordinates: dict[str, float] | None = None,
    extreme_level_trim: float = 0.0,
):
    """Calculate canal metrics, or plot a metrics JSON file with --plot.

    Use --plot-per-level to plot per-level metrics. With multiple files it
    compares each file against the first; --plot-relative expresses differences
    as percentages. Use
    --plot-output to save the figure; otherwise the plot is displayed.
    Pipeline mode requires --dataset-root, --label-map-query and
    --output-derivative-name (or their equivalents in a config file).
    """
    if plot is not None:
        import matplotlib.pyplot as plt

        from spinemira.workflows.metrics.canal.plots import (
            plot_spinal_canal_metrics,
            plot_spinal_canal_level_metrics,
        )

        names = [name.strip() for name in str(plot).split(";")]
        if any(not name for name in names):
            raise ValueError(
                "--plot must contain nonempty paths separated by semicolons"
            )
        paths = [Path(name) for name in names]
        metrics_list = []
        for path in paths:
            with path.open(encoding="utf-8") as metrics_file:
                metrics_list.append(json.load(metrics_file))
        if plot_per_level:
            fig, _ = plot_spinal_canal_level_metrics(
                metrics_list,
                labels=_comparison_labels(paths),
                plot_relative=bool(plot_relative),
            )
        else:
            fig, _ = plot_spinal_canal_metrics(
                metrics_list,
                labels=_comparison_labels(paths),
                plot_relative=plot_relative,
            )
        if plot_output is not None:
            fig.savefig(plot_output)
            plt.close(fig)
        else:
            plt.show()
        return

    if plot_output is not None:
        raise SystemExit("--plot-output requires --plot")
    if plot_per_level:
        raise SystemExit("--plot-per-level requires --plot")
    missing = [
        name
        for name, value in (
            ("dataset_root", dataset_root),
            ("label_map_query", label_map_query),
            ("output_derivative_name", output_derivative_name),
        )
        if value is None
    ]
    if missing:
        raise SystemExit("Missing required argument(s): " + ", ".join(missing))

    assert dataset_root is not None

    wf = calc_canal_metrics_dataset_workflow(
        dataset_root=Path(dataset_root).resolve(),
        label_map_query=label_map_query,
        output_derivative_name=output_derivative_name,
        canal_label=canal_label,
        level_coordinates=level_coordinates,
        extreme_level_trim=extreme_level_trim,
        load_sidecars=load_sidecars,
        overwrite=overwrite,
    )
    wf(worker=worker, rerun=rerun, propagate_rerun=True)


def main():
    setup_logging(filename="calculate_canal_metrics_dataset_workflow.log")
    run_calculate_canal_metrics_dataset_workflow()
