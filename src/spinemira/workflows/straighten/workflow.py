from importlib.metadata import version
import json
import logging
from pathlib import Path

from fileformats.medimage import NiftiGz, NiftiGzX
from pydra.compose import python, workflow

import spinemira
from spinemira.io.mids import get_stem
from spinemira.tasks.mids import (
    find_indexed_derivative,
    index,
    initialize_derivative,
    publish_derivative,
    query_mids,
    resolve_derivative,
)
from spinemira.tasks.morphology import make_straighten_task


logger = logging.getLogger(__name__)


@python.define(outputs=["file"])
def _attach_straightening_sidecar(image: NiftiGz, parameters: dict) -> NiftiGzX:
    """Attach straightening parameters to a resampled image."""
    sidecar = Path.cwd() / "straightening.json"
    sidecar.write_text(json.dumps({"Straightening": parameters}, indent=2) + "\n")
    return NiftiGzX(image.fspath, sidecar)


@workflow.define(outputs=["image", "label_map"])
def straighten_image_workflow(
    image: NiftiGz,
    label_map: NiftiGz,
    spinal_canal_label: int | None,
    output_image_path: Path,
    output_label_map_path: Path,
    overwrite: bool = False,
    smoothing_mm: float | tuple[float, float, float] | None = None,
    centerline_smoothing_mm: float = 5.0,
    additional_interpolation_orders: list[int] | None = None,
    segmentation_interpolation_order: int = 0,
    level_coordinates: dict[int, float] | None = None,
    level_smoothing_mm: float = 0.0,
) -> tuple[NiftiGzX, NiftiGzX]:
    """Straighten and publish an image and its label map.

    Parameters
    ----------
    image : NiftiGz
        Image to straighten, in the same physical space as the label map.
    label_map : NiftiGz
        Segmentation containing the canal and, for level mapping, disc labels.
    spinal_canal_label : int or None
        Canal label used to calculate the centerline. None selects all nonzero
        voxels.
    output_image_path : pathlib.Path
        Destination for the straightened image.
    output_label_map_path : pathlib.Path
        Destination for the straightened label map.
    overwrite : bool, optional
        Whether to overwrite existing outputs. Defaults to False.
    smoothing_mm : float, tuple of float, or None, optional
        Gaussian mask smoothing in millimeters, in x, y, z order. None uses
        half the voxel spacing.
    centerline_smoothing_mm : float, optional
        Lateral centerline smoothing in millimeters. Defaults to 5.
    additional_interpolation_orders : list of int or None, optional
        A single spline interpolation order from 0 to 5 for the image. None
        uses linear interpolation (1).
    segmentation_interpolation_order : int, optional
        Segmentation spline interpolation order from 0 to 5. Defaults to nearest
        neighbor (0).
    level_coordinates : dict of int to float or None, optional
        Disc labels mapped to target output z coordinates in millimeters. At
        least two distinct levels in consistent anatomical order are needed.
    level_smoothing_mm : float, optional
        Additional smoothing in millimeters for the spline used to locate disc
        levels. Defaults to 0.

    Returns
    -------
    image : NiftiGzX
        Straightened image and JSON sidecar.
    label_map : NiftiGzX
        Straightened label map and JSON sidecar.

    See Also
    --------
    spinemira.core.morphology.straightening.straighten : Straightening settings.
    """
    image_sidecar = output_image_path.with_name(get_stem(output_image_path) + ".json")
    label_sidecar = output_label_map_path.with_name(
        get_stem(output_label_map_path) + ".json"
    )
    if (
        all(
            path.exists()
            for path in (
                output_image_path,
                image_sidecar,
                output_label_map_path,
                label_sidecar,
            )
        )
        and not overwrite
    ):
        logger.info(
            f"Outputs exists {output_image_path} and {output_label_map_path}, Reusing."
        )
        return NiftiGzX(output_image_path, image_sidecar), NiftiGzX(
            output_label_map_path, label_sidecar
        )

    logger.info(f"Processing image {image} and label map {label_map}")

    straighten_task = make_straighten_task("image")
    straightened = workflow.add(
        straighten_task(
            label_map=label_map,
            label=spinal_canal_label,
            image=image,
            smoothing_mm=smoothing_mm,
            centerline_smoothing_mm=centerline_smoothing_mm,
            additional_interpolation_orders=additional_interpolation_orders,
            segmentation_interpolation_order=segmentation_interpolation_order,
            level_coordinates=level_coordinates,
            level_smoothing_mm=level_smoothing_mm,
        ),
        name="straighten",
    )
    parameters = {
        "label": spinal_canal_label,
        "smoothing_mm": smoothing_mm,
        "centerline_smoothing_mm": centerline_smoothing_mm,
        "additional_interpolation_orders": additional_interpolation_orders,
        "segmentation_interpolation_order": segmentation_interpolation_order,
        "level_coordinates": level_coordinates,
        "level_smoothing_mm": level_smoothing_mm,
    }
    image_with_sidecar = workflow.add(
        _attach_straightening_sidecar(image=straightened.image, parameters=parameters),
        name="describe_image",
    )
    label_with_sidecar = workflow.add(
        _attach_straightening_sidecar(
            image=straightened.label_map, parameters=parameters
        ),
        name="describe_label_map",
    )
    published_image = workflow.add(
        publish_derivative(
            file=image_with_sidecar.file, destination=output_image_path, overwrite=True
        ),
        name="publish_image",
    ).file
    published_label_map = workflow.add(
        publish_derivative(
            file=label_with_sidecar.file,
            destination=output_label_map_path,
            overwrite=True,
        ),
        name="publish_label_map",
    ).file

    return published_image, published_label_map


@workflow.define(outputs=["images", "label_maps"])
def straighten_dataset_workflow(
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
):
    """Straighten dataset images and their matching label maps.

    Parameters
    ----------
    dataset_root : pathlib.Path
        Root directory of the MIDS dataset.
    image_query : str
        Query selecting images to straighten.
    label_map_query : str
        Query selecting the matching label map for each image.
    output_derivative_name : str, optional
        Name of the output derivative. Defaults to ``"straightened"``.
    overwrite : bool, optional
        Whether to overwrite existing outputs. Defaults to False.
    load_sidecars : bool, optional
        Whether to load sidecars when indexing the dataset. Defaults to False.
    spinal_canal_label : int or None, optional
        Canal label used to calculate the centerline. None selects all nonzero
        voxels.
    smoothing_mm : float, tuple of float, or None, optional
        Gaussian mask smoothing in millimeters, in x, y, z order. None uses
        half the voxel spacing.
    centerline_smoothing_mm : float, optional
        Lateral centerline smoothing in millimeters. Defaults to 5.
    additional_interpolation_orders : list of int or None, optional
        A single spline interpolation order from 0 to 5 for each image. None
        uses linear interpolation (1).
    segmentation_interpolation_order : int, optional
        Segmentation spline interpolation order from 0 to 5. Defaults to nearest
        neighbor (0).
    level_coordinates : dict of int to float or None, optional
        Disc labels mapped to target output z coordinates in millimeters. At
        least two distinct levels in consistent anatomical order are needed.
    level_smoothing_mm : float, optional
        Additional smoothing in millimeters for the spline used to locate disc
        levels. Defaults to 0.

    Returns
    -------
    images : list of NiftiGzX
        Straightened images and JSON sidecars.
    label_maps : list of NiftiGzX
        Straightened label maps and JSON sidecars corresponding to the images.

    See Also
    --------
    straighten_image_workflow : Workflow applied to each image and label map.
    """
    mids = workflow.add(
        index(
            dataset_root=dataset_root,
            include_derivative=True,
            load_sidecars=load_sidecars,
        ),
        name="index_mids",
    )

    initialized_derivative = workflow.add(
        initialize_derivative(
            dataset_root=dataset_root,
            derivative_name=output_derivative_name,
            pipeline_name="straighten - spinemira",
            pipeline_version=version(spinemira.__package__),
        ),
        name="initialize_derivative",
    )

    images = workflow.add(
        query_mids(dataset_root=dataset_root, query=image_query, mids_index=mids.file),
        name="query_dataset",
    )

    label_maps = workflow.add(
        find_indexed_derivative(
            dataset_root=dataset_root,
            mids_index=mids.file,
            flt=label_map_query,
        )
        .split(file=images.files)
        .combine("file"),
        name="find_label_maps",
    )

    out_straightened_images = workflow.add(
        resolve_derivative(derivative_folder=initialized_derivative.path)
        .split(original=images.files)
        .combine("original"),
        name="resolve_image_destination_paths",
    )

    out_straightened_label_maps = workflow.add(
        resolve_derivative(derivative_folder=initialized_derivative.path)
        .split(original=label_maps.file)
        .combine("original"),
        name="resolve_image_label_map_paths",
    )

    straightened = workflow.add(
        straighten_image_workflow(
            overwrite=overwrite,
            spinal_canal_label=spinal_canal_label,
            smoothing_mm=smoothing_mm,
            centerline_smoothing_mm=centerline_smoothing_mm,
            additional_interpolation_orders=additional_interpolation_orders,
            segmentation_interpolation_order=segmentation_interpolation_order,
            level_coordinates=level_coordinates,
            level_smoothing_mm=level_smoothing_mm,
        )
        .split(
            ("image", "label_map", "output_image_path", "output_label_map_path"),
            image=images.files,
            label_map=label_maps.file,
            output_image_path=out_straightened_images.path,
            output_label_map_path=out_straightened_label_maps.path,
        )
        .combine("image"),
        name="straighten_image_workflow",
    )

    return straightened.image, straightened.label_map
