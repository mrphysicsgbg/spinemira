from pathlib import Path

import yaml

from spinemira.core.logging import setup_logging
from spinemira.pipelines.config import with_cli_config
from spinemira.workflows.straighten.workflow import straighten_dataset_workflow


def _parse_value(value):
    """Parse structured command-line values while preserving YAML values."""
    return yaml.safe_load(value) if isinstance(value, str) else value


@with_cli_config()
def run_straighten_dataset_workflow(
    dataset_root: Path,
    image_query: str,
    label_map_query: str,
    output_derivative_name: str = "straightened",
    overwrite: bool = False,
    load_sidecars: bool = False,
    spinal_canal_label: int | None = None,
    smoothing_mm: float | tuple[float, float, float] | None = None,
    centerline_smoothing_mm: float = 5.0,
    additional_interpolation_orders: list[int] | None = None,
    segmentation_interpolation_order: int = 0,
    level_coordinates: dict[int, float] | None = None,
    level_smoothing_mm: float = 0.0,
    rerun: bool = False,
    worker: str = "debug",
):
    """Straighten dataset images and their matching canal segmentations."""
    spinal_canal_label = _parse_value(spinal_canal_label)
    smoothing_mm = _parse_value(smoothing_mm)
    additional_interpolation_orders = _parse_value(additional_interpolation_orders)
    level_coordinates = _parse_value(level_coordinates)
    if isinstance(smoothing_mm, list):
        smoothing_mm = tuple(smoothing_mm)

    wf = straighten_dataset_workflow(
        dataset_root=Path(dataset_root).resolve(),
        image_query=image_query,
        label_map_query=label_map_query,
        output_derivative_name=output_derivative_name,
        overwrite=overwrite,
        load_sidecars=load_sidecars,
        spinal_canal_label=spinal_canal_label,
        smoothing_mm=smoothing_mm,
        centerline_smoothing_mm=centerline_smoothing_mm,
        additional_interpolation_orders=additional_interpolation_orders,
        segmentation_interpolation_order=segmentation_interpolation_order,
        level_coordinates=level_coordinates,
        level_smoothing_mm=level_smoothing_mm,
    )
    return wf(worker=worker, rerun=rerun, propagate_rerun=True)


def main():
    setup_logging(filename="straighten.log")
    run_straighten_dataset_workflow()


if __name__ == "__main__":
    main()
