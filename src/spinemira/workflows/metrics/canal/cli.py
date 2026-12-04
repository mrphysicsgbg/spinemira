import json
from pathlib import Path

from spinemira.core.logging import setup_logging
from spinemira.pipelines.config import with_cli_config
from spinemira.workflows.metrics.canal.workflow import (
    calc_canal_metrics_dataset_workflow,
)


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
    plot: Path | None = None,
    plot_output: Path | None = None,
    level_coordinates: dict[str, float] | None = None,
):
    """Calculate canal metrics, or plot a metrics JSON file with --plot.

    Use --plot-output to save the figure; otherwise the plot is displayed.
    Pipeline mode requires --dataset-root, --label-map-query and
    --output-derivative-name (or their equivalents in a config file).
    """
    if plot is not None:
        import matplotlib.pyplot as plt

        from spinemira.workflows.metrics.canal.workflow import plot_spinal_canal_metrics

        with Path(plot).open(encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)
        fig, _ = plot_spinal_canal_metrics(metrics)
        if plot_output is not None:
            fig.savefig(plot_output)
            plt.close(fig)
        else:
            plt.show()
        return

    if plot_output is not None:
        raise SystemExit("--plot-output requires --plot")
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
        load_sidecars=load_sidecars,
        overwrite=overwrite,
    )
    wf(worker=worker, rerun=rerun, propagate_rerun=True)


def main():
    setup_logging(filename="calculate_canal_metrics_dataset_workflow.log")
    run_calculate_canal_metrics_dataset_workflow()
