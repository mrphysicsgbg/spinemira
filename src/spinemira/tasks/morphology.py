from fileformats.medimage import NiftiGz
from pydra.compose import python
from pathlib import Path

import SimpleITK as sitk

from spinemira.core.io import load_image, load_label_map
from spinemira.core.morphology import straightening


@python.define(outputs=["label_map", "additional_images"])
def straighten(
    label_map: NiftiGz,
    label: int | list[int] | None = None,
    smoothing_mm: float | tuple[float, float, float] | None = None,
    centerline_smoothing_mm: float = 5.0,
    additional_images: list[NiftiGz] | None = None,
    additional_interpolation_orders: list[int] | None = None,
    segmentation_interpolation_order: int = 0,
    level_coordinates: dict[int, float] | None = None,
    level_smoothing_mm: float = 0.0,
) -> tuple[NiftiGz, list[NiftiGz] | None]:
    """Straighten a canal label map and optional images into NIfTI files.

    Parameters
    ----------
    label_map : NiftiGz
        Segmentation containing the canal and, when level mapping is requested,
        the specified disc labels. It is loaded in LPS orientation.
    label : int, list of int, or None, optional
        Canal labels used to calculate the centerline. None selects all nonzero
        voxels.
    smoothing_mm : float, tuple of float, or None, optional
        Gaussian mask smoothing in millimeters, in x, y, z order. None uses half
        the voxel spacing.
    centerline_smoothing_mm : float, optional
        Lateral centerline smoothing in millimeters. Defaults to 5.
    additional_images : list of NiftiGz or None, optional
        Images in the same physical space to straighten with the segmentation.
    additional_interpolation_orders : list of int or None, optional
        One spline interpolation order from 0 to 5 per additional image. None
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
    label_map : NiftiGz
        Straightened segmentation file.
    additional_images : list of NiftiGz or None
        Straightened image files in input order, or None if no additional images
        were supplied.

    See Also
    --------
    spinemira.core.morphology.straightening.straighten : Core implementation.
    """
    return _straighten(
        label_map,
        label,
        smoothing_mm,
        centerline_smoothing_mm,
        additional_images,
        additional_interpolation_orders,
        segmentation_interpolation_order,
        level_coordinates,
        level_smoothing_mm,
    )


def make_straighten_task(*input_names: str) -> python.Task:
    """Create a straightening task with named additional image inputs.

    Parameters
    ----------
    *input_names : str
        Names of additional NIfTI image inputs. Each name becomes a keyword
        argument and output of the returned task. Their order determines the
        order of ``additional_interpolation_orders``.

    Returns
    -------
    python.Task
        Task with the same settings as :func:`straighten`, with a ``label_map``
        output and one output for each named image input.

    Raises
    ------
    ValueError
        If input names are duplicated, invalid identifiers, or reserved for
        other task inputs.

    See Also
    --------
    straighten : Task accepting additional images as a list.
    """
    reserved_names = {
        "label_map",
        "label",
        "smoothing_mm",
        "centerline_smoothing_mm",
        "additional_images",
        "additional_interpolation_orders",
        "segmentation_interpolation_order",
        "level_coordinates",
        "level_smoothing_mm",
        "function",
    }
    if len(set(input_names)) != len(input_names):
        raise ValueError("additional image input names must be unique")
    if any(not name.isidentifier() or name in reserved_names for name in input_names):
        raise ValueError(
            "additional image input names must be valid, non-reserved identifiers"
        )

    @python.define(
        inputs={name: NiftiGz for name in input_names},
        outputs={"label_map": NiftiGz, **{name: NiftiGz for name in input_names}},
        name="straighten",
    )
    def named_straighten(
        label_map: NiftiGz,
        label: int | list[int] | None = None,
        smoothing_mm: float | tuple[float, float, float] | None = None,
        centerline_smoothing_mm: float = 5.0,
        additional_interpolation_orders: list[int] | None = None,
        segmentation_interpolation_order: int = 0,
        level_coordinates: dict[int, float] | None = None,
        level_smoothing_mm: float = 0.0,
        **additional_images: NiftiGz,
    ):
        straightened_label_map, straightened_images = _straighten(
            label_map,
            label,
            smoothing_mm,
            centerline_smoothing_mm,
            [additional_images[name] for name in input_names] if input_names else None,
            additional_interpolation_orders,
            segmentation_interpolation_order,
            level_coordinates,
            level_smoothing_mm,
        )
        if straightened_images is None:
            return straightened_label_map
        return (straightened_label_map, *straightened_images)

    return named_straighten


def _straighten(
    label_map: NiftiGz,
    label: int | list[int] | None,
    smoothing_mm: float | tuple[float, float, float] | None,
    centerline_smoothing_mm: float,
    additional_images: list[NiftiGz] | None,
    additional_interpolation_orders: list[int] | None,
    segmentation_interpolation_order: int,
    level_coordinates: dict[int, float] | None,
    level_smoothing_mm: float,
) -> tuple[NiftiGz, list[NiftiGz] | None]:
    segmentation = load_label_map(label_map.fspath, pixel_type=sitk.sitkUnknown)
    images = (
        [
            load_image(image.fspath, pixel_type=sitk.sitkUnknown)
            for image in additional_images
        ]
        if additional_images is not None
        else None
    )
    result = straightening.straighten(
        label_map=segmentation,
        label=label,
        smoothing_mm=smoothing_mm,
        centerline_smoothing_mm=centerline_smoothing_mm,
        additional_images=images,
        additional_interpolation_orders=additional_interpolation_orders,
        segmentation_interpolation_order=segmentation_interpolation_order,
        level_coordinates=level_coordinates,
        level_smoothing_mm=level_smoothing_mm,
    )
    if isinstance(result, tuple):
        straightened_label_map, straightened_images = result
    else:
        straightened_label_map = result
        straightened_images = None

    output_path = Path.cwd() / "straightened_label_map.nii.gz"
    sitk.WriteImage(straightened_label_map, output_path)
    outputs = None
    if straightened_images is not None:
        outputs = []
        for index, image in enumerate(straightened_images):
            image_path = Path.cwd() / f"straightened_image_{index}.nii.gz"
            sitk.WriteImage(image, image_path)
            outputs.append(NiftiGz(image_path))

    return NiftiGz(output_path), outputs
