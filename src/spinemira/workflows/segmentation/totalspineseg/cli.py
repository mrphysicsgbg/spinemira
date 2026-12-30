from pathlib import Path

from spinemira.core.logging import setup_logging
from spinemira.pipelines.config import with_cli_config
from spinemira.workflows.segmentation.totalspineseg.workflow import (
    segment_dataset_workflow,
)


@with_cli_config()
def run_segment_dataset_workflow(
    dataset_root: Path,
    image_query: str,
    totalspineseg_data_dir: Path,
    output_derivative_name: str = "totalspineseg",
    device: str = "cpu",
    totalspineseg_executable: str = "totalspineseg",
    totalspineseg_quiet: bool = False,
    overwrite: bool = False,
    sagittal_first: bool = False,
    sagittal_query: str = '`vp` == "sag"',
    axial_query: str = '`vp` == "ax"',
    rerun: bool = False,
    worker: str = "debug",
    no_stalling: bool = True,
    batch_size: int = 1,
):
    """Segment a dataset with TotalSpineSeg.

    Parameters
    ----------
    dataset_root : Path
        Root directory of the dataset.
    image_query : str
        Query selecting images to segment.
    totalspineseg_data_dir : Path
        Directory containing TotalSpineSeg model data.
    output_derivative_name : str, optional
        Name of the output derivative, by default "totalspineseg".
    device : str, optional
        Inference device, by default "cpu".
    totalspineseg_executable : str, optional
        TotalSpineSeg executable or path, by default "totalspineseg".
    totalspineseg_quiet : bool, optional
        Suppress TotalSpineSeg output, by default False.
    overwrite : bool, optional
        Replace existing outputs, by default False.
    sagittal_first : bool, optional
        Segment sagittal images first and use them as axial localizers,
        by default False.
    sagittal_query : str, optional
        Query selecting sagittal images, by default ``'`vp` == "sag"'``.
    axial_query : str, optional
        Query selecting axial images, by default ``'`vp` == "ax"'``.
    rerun : bool, optional
        Rerun the workflow and its tasks, by default False.
    worker : str, optional
        Pydra worker used to execute the workflow, by default "debug".
    no_stalling : bool, optional
        Pass ``--no-stalling`` to TotalSpineSeg, by default True.
    batch_size : int, optional
        Maximum number of images per TotalSpineSeg invocation, by default 1.

    Returns
    -------
    object
        The Pydra workflow execution result.
    """
    wf = segment_dataset_workflow(
        dataset_root=Path(dataset_root).resolve(),
        image_query=image_query,
        totalspineseg_data_dir=Path(totalspineseg_data_dir).resolve(),
        output_derivative_name=output_derivative_name,
        device=device,
        totalspineseg_executable=totalspineseg_executable,
        totalspineseg_quiet=totalspineseg_quiet,
        no_stalling=no_stalling,
        batch_size=batch_size,
        overwrite=overwrite,
        sagittal_first=sagittal_first,
        sagittal_query=sagittal_query,
        axial_query=axial_query,
    )
    return wf(worker=worker, rerun=rerun, propagate_rerun=True)


def main():
    setup_logging(filename="totalspineseg_segment.log")
    run_segment_dataset_workflow()
