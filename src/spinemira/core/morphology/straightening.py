import logging
from pathlib import Path
from numbers import Integral
from typing import Literal, cast
import warnings

import SimpleITK as sitk
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.interpolate import PchipInterpolator, splprep, splev
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from spinemira.core.io import load_image, load_label_map
from spinemira.pipelines.config import with_cli_config

logger = logging.getLogger(__name__)


def straighten_coord(
    curve_points_physical,
    images,
    orders=None,
    si_padding_mm=0.0,
    target_curve_point_spacing_mm=None,
):
    """
    Straightens a 3D image loaded with LPS orientation (SimpleITK) so that a curved centerline becomes vertical
    (along Superior-Inferior axis), keeping the full original Left–Right and Posterior–Anterior size.

    TODO: Currently there is a problem with straighten of label maps with labels only consisting of single voxels.

    Parameters
    ----------
    curve_points_physical : array_like, shape (N, 3)
        3D points representing the curved centerline as physical points.
    images : sitk.Image or list of sitk.Image
        One or more 3D SimpleITK images to be straightened.
    orders : int or list of int, optional
        Interpolation order(s) for `scipy.ndimage.map_coordinates`. Defaults to 1 (linear).
    si_padding_mm: float, optional
        Extra length in mm to add before and after the centerline path. Default is 0 (no padding).
    target_curve_point_spacing_mm : float, optional
        If given, forces the input curve points to map to positions spaced
        this distance apart along the straightened superior–inferior axis.
        Output voxel spacing is unchanged.

    Returns
    -------
    list of sitk.Image
        The straightened image(s), with the curved centerline mapped to the Superior-Inferior axis.
    """

    warnings.warn("Use straighten instead", DeprecationWarning, stacklevel=2)

    if not isinstance(images, (list, tuple)):
        images = [images]

    if not isinstance(orders, (list, tuple)):
        orders = [orders] * len(images) if orders is not None else [1] * len(images)

    image_arrs = [sitk.GetArrayViewFromImage(image) for image in images]
    S, P, L = image_arrs[0].shape  # Superior-Inferior, Posterior-Anterior, Left-Right
    spacing = images[0].GetSpacing()

    # Convert physical to voxel indices
    curve_points = np.array(
        [
            images[0].TransformPhysicalPointToContinuousIndex(p)[::-1]
            for p in curve_points_physical
        ]
    )

    # Sort curve points along S-direction
    curve_points = curve_points[curve_points[:, 0].argsort()]

    # Fit spline in voxel space
    tck, u = splprep(curve_points.T, s=0)

    # Compute cumulative arc length (in voxel units)
    diffs = np.diff(curve_points, axis=0)
    seglen = np.linalg.norm(diffs, axis=1)
    arc_lengths = np.concatenate(([0], np.cumsum(seglen)))
    total_arc_len = arc_lengths[-1] * spacing[2]  # mm

    # Decide how many SI samples
    spacing_si = spacing[2]

    if target_curve_point_spacing_mm is not None:
        # TODO: It would be good to scale the output spacing in the SI direction.

        output_height = int(
            round((len(curve_points) - 1) * target_curve_point_spacing_mm / spacing_si)
        )

        # Target positions for each original curve point
        target_positions = np.arange(len(arc_lengths)) * target_curve_point_spacing_mm

        # Map straightened SI coordinates (mm) -> original arc length (mm)
        si_coords = np.arange(output_height) * spacing_si
        arc_coords_mm = np.interp(
            si_coords,
            target_positions,
            arc_lengths * spacing[2],
            left=arc_lengths[0] * spacing[2],
            right=arc_lengths[-1] * spacing[2],
        )

        # Convert back to normalized spline parameter u
        u_for_output = np.interp(arc_coords_mm, arc_lengths * spacing[2], u)
    else:
        output_height = int(total_arc_len / spacing_si)

        # Default: uniform SI spacing along arc length
        u_for_output = np.linspace(0, 1, output_height)

    # Interpolated curve and tangents
    curve_interp = np.vstack(splev(u_for_output, tck)).T
    tangents = np.vstack(splev(u_for_output, tck, der=1)).T
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)

    # Check if padding should be added
    pad_len_voxels = int(round(si_padding_mm / spacing_si))
    if pad_len_voxels > 0:
        # TODO: The padded tangents seems to yield strange morphological changes. Probably need to
        # pad using interpolation of several curve points (not only using the last or first tangent).

        head_point, head_tangent = curve_interp[0], tangents[0]
        pad_start = [
            head_point - head_tangent * spacing_si * i
            for i in reversed(range(1, pad_len_voxels + 1))
        ]

        tail_point, tail_tangent = curve_interp[-1], tangents[-1]
        pad_end = [
            tail_point + tail_tangent * spacing_si * i
            for i in range(1, pad_len_voxels + 1)
        ]

        padded_curve = np.vstack(pad_start + [*curve_interp] + pad_end)
        padded_tangents = np.vstack(
            [head_tangent] * pad_len_voxels
            + [*tangents]
            + [tail_tangent] * pad_len_voxels
        )
    else:
        padded_curve = curve_interp
        padded_tangents = tangents

    # Sampling grid in PA–LR plane
    pa_coords, lr_coords = np.meshgrid(np.arange(P), np.arange(L), indexing="ij")
    pa_offsets = -(pa_coords - P // 2)  # flip PA
    lr_offsets = lr_coords - L // 2

    straightened_arrs = [
        np.zeros((len(padded_curve), P, L), dtype=image_arr.dtype)
        for image_arr in image_arrs
    ]

    for i in range(len(padded_curve)):
        center = padded_curve[i]
        tangent = padded_tangents[i]

        ref = np.array([0, 0, 1]) if abs(tangent[2]) < 0.9 else np.array([0, 1, 0])
        normal = np.cross(tangent, ref)
        normal /= np.linalg.norm(normal)
        binormal = np.cross(tangent, normal)

        coords = (
            center[:, None, None]
            + normal[:, None, None] * pa_offsets
            + binormal[:, None, None] * lr_offsets
        )

        zz, yy, xx = coords
        for j in range(len(images)):
            straightened_arrs[j][i] = map_coordinates(
                image_arrs[j], [zz, yy, xx], order=orders[j], mode="constant", cval=0.0
            )

    straightened_images = []
    for i, straightened_arr in enumerate(straightened_arrs):
        straightened = sitk.GetImageFromArray(straightened_arr)
        straightened.SetSpacing(images[i].GetSpacing())  # keep original spacing
        straightened_images.append(straightened)

    return straightened_images


def straighten(
    label_map: sitk.Image,
    label: int | list[int] | None = None,
    smoothing_mm: float | tuple[float, float, float] | None = None,
    centerline_smoothing_mm: float = 5.0,
    additional_images: list[sitk.Image] | None = None,
    additional_interpolation_orders: list[int] | None = None,
    segmentation_interpolation_order: int = 0,
    level_coordinates: dict[int, float] | None = None,
    level_smoothing_mm: float = 0.0,
) -> sitk.Image | tuple[sitk.Image, list[sitk.Image]]:
    """Straighten a canal segmentation and optionally associated images.

    Parameters
    ----------
    label_map : sitk.Image
        Scalar 3D segmentation oriented to LPS. It must contain the canal
        and, when level mapping is requested, the specified disc labels.
    label : int, list of int, or None, optional
        Canal labels used to calculate the centerline. None selects all nonzero voxels.
    smoothing_mm : float, tuple of float, or None, optional
        Gaussian mask smoothing in millimeters, in x, y, z order. None uses half the voxel spacing.
    centerline_smoothing_mm : float, optional
        Lateral centerline smoothing in millimeters; defaults to 3.
    additional_images : list of sitk.Image or None, optional
        Images in the same physical space to straighten with the segmentation.
    additional_interpolation_orders : list of int or None, optional
        One spline order per additional image, from 0 to 5. Defaults to linear (1).
    segmentation_interpolation_order : int, optional
        Spline order from 0 to 5; defaults to nearest neighbor (0).
    level_coordinates : dict of int to float or None, optional
        Disc labels mapped to target output z coordinates in millimeters.
        At least two distinct levels in consistent anatomical order are needed.
    level_smoothing_mm : float, optional
        Additional smoothing in millimeters for the spline used to locate disc
        levels, without changing the spline used to resample images.

    Returns
    -------
    sitk.Image or tuple of (sitk.Image, list of sitk.Image)
        Straightened segmentation and, when ``additional_images`` is provided,
        the straightened images in input order.

    Raises
    ------
    ValueError
        If the segmentation, centerline, interpolation orders, or spinal
        level mapping are invalid.
    """
    if additional_interpolation_orders is not None:
        if additional_images is None or len(additional_interpolation_orders) != len(
            additional_images
        ):
            raise ValueError("provide one interpolation order per additional image")
    orders_to_check = [segmentation_interpolation_order] + (
        additional_interpolation_orders or []
    )
    if any(
        not isinstance(order, Integral) or not 0 <= order <= 5
        for order in orders_to_check
    ):
        raise ValueError("interpolation orders must be integers from 0 to 5")

    centers, tangents, _, spline_points, _ = _centerline_geometry(
        label_map, label, smoothing_mm, centerline_smoothing_mm
    )

    return _resample_along_centerline(
        label_map,
        centers,
        tangents,
        interpolation_order=segmentation_interpolation_order,
        spline_points=spline_points,
        level_coordinates=level_coordinates,
        additional_images=additional_images,
        additional_interpolation_orders=additional_interpolation_orders,
        level_smoothing_mm=level_smoothing_mm,
    )


def _resample_along_centerline(
    label_map: sitk.Image,
    centers: np.ndarray,
    tangents: np.ndarray,
    reference: sitk.Image | None = None,
    interpolation_order: int = 0,
    output_z_origin: float = 0.0,
    spline_points: np.ndarray | None = None,
    level_coordinates: dict[int, float] | None = None,
    additional_images: list[sitk.Image] | None = None,
    additional_interpolation_orders: list[int] | None = None,
    level_smoothing_mm: float = 0.0,
) -> sitk.Image | tuple[sitk.Image, list[sitk.Image]]:
    """Resample images in planes perpendicular to a centerline.

    Parameters
    ----------
    label_map : sitk.Image
        Primary scalar 3D image to resample.
    centers : numpy.ndarray, shape (N, 3)
        Centerline positions in reference image-axis millimeters.
    tangents : numpy.ndarray, shape (N, 3)
        Unit tangents in reference image-axis coordinates.
    reference : sitk.Image or None, optional
        Image defining centerline coordinates and output spacing. Defaults to
        ``label_map``; it must also contain disc labels when levels are mapped.
    interpolation_order : int, optional
        Primary image spline interpolation order, from 0 to 5.
    output_z_origin : float, optional
        Output z origin in millimeters when level mapping is not used.
    spline_points : numpy.ndarray or None, optional
        Spline input points in reference image-axis millimeters. Required when
        ``level_coordinates`` is supplied.
    level_coordinates : dict of int to float or None, optional
        Disc labels mapped to target output z coordinates in millimeters.
        At least two distinct, consistently ordered levels are required.
    additional_images : list of sitk.Image or None, optional
        Other images in the same physical space to sample on the same planes.
    additional_interpolation_orders : list of int or None, optional
        One interpolation order per additional image; defaults to linear.
    level_smoothing_mm : float, optional
        Additional lateral smoothing in millimeters for locating disc levels.

    Returns
    -------
    sitk.Image or tuple of (sitk.Image, list of sitk.Image)
        Straightened primary image, and, if ``additional_images`` was provided,
        the straightened additional images in input order.

    Notes
    -----
    The output uses a local coordinate system with the centerline at x = y = 0.
    The transverse field of view is cropped using the selected mode across all
    images; if no points qualify, the full sampling grid is retained.
    Level mapping preserves the original number of centerline samples and
    adjusts output z spacing to cover the mapped extent. It uses linear scaling
    between disc planes and extends the nearest interval beyond each end.
    """
    if reference is None:
        reference = label_map
    input_images = [label_map, *(additional_images or [])]

    orders = [interpolation_order] + (
        additional_interpolation_orders
        if additional_interpolation_orders is not None
        else [1] * len(input_images[1:])
    )

    spacing = np.asarray(reference.GetSpacing())
    if level_coordinates is not None:
        logger.info("Mapping disc centroids to spinal level coordinates")

        if spline_points is None:
            raise ValueError("spline_points are required for spinal level mapping")

        positions = _spinal_level_positions(
            reference, reference, spline_points, level_coordinates, level_smoothing_mm
        )

        if len(positions) < 2:
            raise ValueError("at least two spinal levels are required")

        pairs = sorted(
            (level_coordinates[label], position)
            for label, position in positions.items()
        )

        target, source = np.asarray(pairs).T
        if np.any(np.diff(target) <= 0):
            raise ValueError("spinal level coordinates must be distinct")

        source_steps = np.diff(source)
        if not (np.all(source_steps > 0) or np.all(source_steps < 0)):
            raise ValueError(
                "spinal levels must follow the same order along the centerline"
            )

        spline, parameters, _, arc = _spline_table(
            spline_points, max(1000, 20 * len(spline_points))
        )

        # Extend the first and last mapping segments to the spline endpoints.
        first_source = 0.0 if source[0] < source[-1] else arc[-1]
        last_source = arc[-1] if source[0] < source[-1] else 0.0
        lower = target[0] + (first_source - source[0]) * (target[1] - target[0]) / (
            source[1] - source[0]
        )
        upper = target[-1] + (last_source - source[-1]) * (target[-1] - target[-2]) / (
            source[-1] - source[-2]
        )
        output_z = np.linspace(lower, upper, len(centers))
        spacing[2] = (upper - lower) / (len(centers) - 1)
        source_z = np.interp(output_z, target, source)
        below = output_z < target[0]
        above = output_z > target[-1]
        source_z[below] = source[0] + (output_z[below] - target[0]) * (
            source[1] - source[0]
        ) / (target[1] - target[0])
        source_z[above] = source[-1] + (output_z[above] - target[-1]) * (
            source[-1] - source[-2]
        ) / (target[-1] - target[-2])
        centers, tangents = _evaluate_centerline(spline, parameters, arc, source_z)
        output_z_origin = float(output_z[0])

    reference_direction = np.asarray(reference.GetDirection()).reshape(3, 3)
    image_data = []
    for image, order in zip(input_images, orders):
        array = sitk.GetArrayFromImage(image)
        if order > 0 and not np.issubdtype(array.dtype, np.floating):
            array = array.astype(np.float32)

        direction = np.asarray(image.GetDirection()).reshape(3, 3)
        transform = np.linalg.solve(direction, reference_direction)
        offset = np.linalg.solve(
            direction, np.asarray(reference.GetOrigin()) - np.asarray(image.GetOrigin())
        )

        image_data.append(
            (array, np.asarray(image.GetSpacing()), transform, offset, order)
        )

    slice_count = len(centers)

    # Cover the reference image even for oblique planes and off-center curves.
    diagonal = np.linalg.norm(
        np.asarray(reference.GetSize()) * np.asarray(reference.GetSpacing())
    )
    nx = 2 * int(np.ceil(diagonal / spacing[0])) + 1
    ny = 2 * int(np.ceil(diagonal / spacing[1])) + 1
    x, y = np.meshgrid(
        (np.arange(nx) - nx // 2) * spacing[0], (np.arange(ny) - ny // 2) * spacing[1]
    )
    results = [
        np.zeros((slice_count, ny, nx), dtype=data[0].dtype) for data in image_data
    ]
    previous_x = np.array([1.0, 0.0, 0.0])
    occupied_y = np.zeros(ny, dtype=bool)
    occupied_x = np.zeros(nx, dtype=bool)

    logger.info(
        "Resampling %d image(s) along the centerline (%d planes)",
        len(input_images),
        slice_count,
    )

    for i, (center, tangent) in enumerate(zip(centers, tangents)):
        axis_x = previous_x - np.dot(previous_x, tangent) * tangent

        if np.linalg.norm(axis_x) < 1e-8:
            ref = np.eye(3)[np.argmin(np.abs(tangent))]
            axis_x = ref - np.dot(ref, tangent) * tangent

        axis_x /= np.linalg.norm(axis_x)
        axis_y = np.cross(tangent, axis_x)
        previous_x = axis_x
        grid = (
            center[:, None, None]
            + axis_x[:, None, None] * x
            + axis_y[:, None, None] * y
        )

        for result, (array, image_spacing, transform, offset, order) in zip(
            results, image_data
        ):
            image_grid = (
                np.einsum("ij,jkl->ikl", transform, grid) + offset[:, None, None]
            )
            indices = image_grid / image_spacing[:, None, None]
            result[i] = map_coordinates(
                array,
                indices[::-1],
                order=cast(Literal[0, 1, 2, 3, 4, 5], order),
                mode="constant",
                cval=0,
            )

    logger.info("Cropping resampled transverse field of view")
    for result in results:
        occupied_y |= np.any(result != 0, axis=(0, 2))
        occupied_x |= np.any(result != 0, axis=(0, 1))
    if np.any(occupied_x) and np.any(occupied_y):
        y_min, y_max = np.flatnonzero(occupied_y)[[0, -1]]
        x_min, x_max = np.flatnonzero(occupied_x)[[0, -1]]
    else:
        y_min, y_max, x_min, x_max = 0, ny - 1, 0, nx - 1

    outputs = []
    for result in results:
        output = sitk.GetImageFromArray(result[:, y_min : y_max + 1, x_min : x_max + 1])
        output.SetSpacing(tuple(spacing))
        output.SetOrigin(
            (
                (x_min - nx // 2) * spacing[0],
                (y_min - ny // 2) * spacing[1],
                output_z_origin,
            )
        )
        outputs.append(output)

    return outputs[0] if additional_images is None else (outputs[0], outputs[1:])


def _spinal_level_positions(
    disc_segmentation: sitk.Image,
    reference: sitk.Image,
    spline_points: np.ndarray,
    level_coordinates: dict[int, float],
    level_smoothing_mm: float = 0.0,
) -> dict[int, float]:
    """Locate the normal planes that contain disc centroids.

    Parameters
    ----------
    disc_segmentation : sitk.Image
        Scalar 3D image containing the disc labels.
    reference : sitk.Image
        Image defining the centerline's image-axis coordinate system.
    spline_points : numpy.ndarray, shape (N, 3)
        Spline input points in reference image-axis millimeters.
    level_coordinates : dict of int to float
        Disc labels mapped to target z coordinates in millimeters. Only the
        labels are used to locate the planes.
    level_smoothing_mm : float, optional
        Additional lateral Gaussian smoothing in millimeters for the mapping
        spline; the original resampling spline is unchanged.

    Returns
    -------
    dict of int to float
        Disc labels mapped to arc lengths in millimeters along the original
        resampling spline, measured from its first point.

    Raises
    ------
    ValueError
        If a label is missing, inputs are invalid, or no normal plane through
        a centroid is found.

    Notes
    -----
    If multiple normal planes contain a centroid, the closest spline point is
    selected. The mapping spline and resampling spline share image z as their
    parameter, even when additional mapping smoothing is used.
    """
    array = sitk.GetArrayViewFromImage(disc_segmentation)
    direction = np.asarray(disc_segmentation.GetDirection()).reshape(3, 3)
    reference_direction = np.asarray(reference.GetDirection()).reshape(3, 3)
    spacing = np.asarray(disc_segmentation.GetSpacing())
    offset = np.asarray(disc_segmentation.GetOrigin()) - np.asarray(
        reference.GetOrigin()
    )

    spline, parameters, curve, arc = _spline_table(
        spline_points, max(1000, 20 * len(spline_points))
    )

    if level_smoothing_mm:
        # Sample uniformly in image z before smoothing: spline input points
        # may have gaps at the extrapolated endpoints.
        count = max(
            2,
            int(np.ceil((parameters[-1] - parameters[0]) / reference.GetSpacing()[2]))
            + 1,
        )
        z = np.linspace(parameters[0], parameters[-1], count)
        mapping_points = spline(z)
        mapping_points[:, :2] = gaussian_filter1d(
            mapping_points[:, :2],
            level_smoothing_mm / (z[1] - z[0]),
            axis=0,
            mode="nearest",
        )
        spline = PchipInterpolator(z, mapping_points, axis=0)
        curve = spline(parameters)

    derivative = spline.derivative()
    tangents = derivative(parameters)

    positions = {}
    for label in level_coordinates:
        indices = np.argwhere(array == label)
        if not len(indices):
            logger.warning(f"disc label {label} is absent from the segmentation")
            continue

        centroid = np.linalg.solve(
            reference_direction,
            direction @ (indices[:, ::-1].mean(axis=0) * spacing) + offset,
        )

        values = np.einsum("ij,ij->i", curve - centroid, tangents)
        roots = list(parameters[np.flatnonzero(values == 0)])

        for i in np.flatnonzero(values[:-1] * values[1:] < 0):
            roots.append(
                brentq(
                    lambda u: np.dot(spline(u) - centroid, derivative(u)),
                    parameters[i],
                    parameters[i + 1],
                )
            )

        if not roots:
            logger.warning(
                f"no normal plane through centroid of disc label {label} intersects the centerline"
            )
            continue

        u = min(roots, key=lambda value: np.linalg.norm(spline(value) - centroid))
        positions[label] = float(np.interp(u, parameters, arc))

    return positions


def _centerline_geometry(
    label_map: sitk.Image,
    label: int | list[int] | None = None,
    smoothing_mm: float | tuple[float, float, float] | None = None,
    centerline_smoothing_mm: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calculate the centerline and supporting spline geometry.

    Parameters
    ----------
    label_map : sitk.Image
        Scalar 3D segmentation oriented to LPS.
    label : int, list of int, or None, optional
        Canal labels. If None, all nonzero voxels are selected.
    smoothing_mm : float, tuple of float, or None, optional
        Gaussian mask smoothing in millimeters, in image x, y, z order.
        None uses half the voxel spacing.
    centerline_smoothing_mm : float, optional
        Gaussian smoothing of lateral centerline positions in millimeters.

    Returns
    -------
    centers, tangents, mask, spline_points, curve : tuple of numpy.ndarray
        Sampled positions, unit tangents, selected mask, spline input points,
        and densely sampled spline. Positions use image-axis millimeters;
        the mask uses array (z, y, x) order.
    """
    logger.info("Preparing and smoothing the canal segmentation")
    mask, smooth, spacing = _prepare_centerline_mask(
        label_map, label, smoothing_mm, centerline_smoothing_mm
    )

    logger.info("Tracing the canal skeleton")
    points = _skeleton_path(smooth, spacing)

    logger.info("Fitting and sampling the centerline spline")
    physical, start_z, end_z = _prepare_spline_points(
        points, mask, spacing, centerline_smoothing_mm
    )
    centers, tangents, curve = _sample_centerline(physical, start_z, end_z, spacing)

    return centers, tangents, mask, physical, curve


def _prepare_centerline_mask(
    label_map: sitk.Image,
    label: int | list[int] | None,
    smoothing_mm: float | tuple[float, float, float] | None,
    centerline_smoothing_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate the segmentation and prepare the mask for skeletonization.

    Parameters
    ----------
    label_map : sitk.Image
        Scalar 3D segmentation oriented to LPS.
    label : int, list of int, or None
        Selected labels, or None to select all nonzero voxels.
    smoothing_mm : float, tuple of float, or None
        Gaussian mask smoothing in image x, y, z millimeters. None uses half
        the voxel spacing.
    centerline_smoothing_mm : float
        Lateral centerline smoothing in millimeters, validated here.

    Returns
    -------
    mask, smooth, spacing : tuple of numpy.ndarray
        Original and smoothed boolean masks in z, y, x array order, and voxel
        spacing in x, y, z order.

    Raises
    ------
    ValueError
        If the image, segmentation, or smoothing parameters are invalid.
    """
    if label_map.GetDimension() != 3 or label_map.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("label_map must be a scalar 3D image")

    if (
        sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(
            label_map.GetDirection()
        )
        != "LPS"
    ):
        raise ValueError("label_map must be LPS oriented")

    array = sitk.GetArrayFromImage(label_map)
    mask = np.isin(array, label) if label is not None else array > 0

    if not np.any(mask):
        raise ValueError("selected segmentation is empty")

    if not np.isfinite(centerline_smoothing_mm) or centerline_smoothing_mm < 0:
        raise ValueError("centerline_smoothing_mm must be finite and non-negative")

    spacing = np.asarray(label_map.GetSpacing())

    sigma_mm = (
        spacing / 2 if smoothing_mm is None else np.asarray(smoothing_mm, dtype=float)
    )

    if sigma_mm.ndim == 0:
        sigma_mm = np.full(3, sigma_mm)

    if (
        sigma_mm.shape != (3,)
        or not np.all(np.isfinite(sigma_mm))
        or np.any(sigma_mm < 0)
    ):
        raise ValueError(
            "smoothing_mm must be a finite non-negative scalar or (x, y, z) tuple"
        )

    if np.any(sigma_mm):
        smooth = (
            gaussian_filter(
                mask.astype(float), (sigma_mm / spacing)[::-1], mode="constant"
            )
            >= 0.5
        )

        if not np.any(smooth):
            raise ValueError(
                "smoothing removed the selected segmentation; reduce smoothing_mm"
            )
    else:
        smooth = mask

    return mask, smooth, spacing


def _skeleton_path(mask: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Trace a shortest path through the mask skeleton.

    Parameters
    ----------
    mask : numpy.ndarray
        Boolean segmentation in z, y, x array order.
    spacing : numpy.ndarray, shape (3,)
        Voxel spacing in x, y, z order, in millimeters.

    Returns
    -------
    numpy.ndarray, shape (N, 3)
        Ordered skeleton voxel indices in z, y, x order. Side branches are
        excluded by selecting a shortest path between the extreme slices.

    Raises
    ------
    ValueError
        If the skeleton is too short, disconnected, or skips a slice.
    """

    skeleton = skeletonize(mask)
    points = np.argwhere(skeleton)

    if len(points) < 2:
        raise ValueError(
            "skeleton must span at least two slices; try reducing smoothing_mm"
        )

    # Follow one shortest path from the first to the last skeleton slice.
    # This discards side branches instead of feeding them into the spline.
    lookup = {tuple(point): i for i, point in enumerate(points)}
    rows, cols, weights = [], [], []

    for i, point in enumerate(points):
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dz == dy == dx == 0:
                        continue
                    j = lookup.get((point[0] + dz, point[1] + dy, point[2] + dx))
                    if j is not None:
                        rows.append(i)
                        cols.append(j)
                        weights.append(np.linalg.norm(np.array([dx, dy, dz]) * spacing))

    graph = coo_matrix(
        (
            np.asarray(weights),
            (np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)),
        ),
        shape=(len(points), len(points)),
    ).tocsr()

    starts = np.flatnonzero(points[:, 0] == points[:, 0].min())
    ends = np.flatnonzero(points[:, 0] == points[:, 0].max())

    if points[starts[0], 0] == points[ends[0], 0]:
        raise ValueError("skeleton must span at least two slices")

    distances, predecessors, _ = dijkstra(
        graph, directed=False, indices=starts, min_only=True, return_predecessors=True
    )

    end = int(ends[np.argmin(distances[ends])])

    if not np.isfinite(distances[end]):
        raise ValueError("skeleton endpoints are disconnected; adjust smoothing_mm")

    path = []
    while end != -9999:
        path.append(points[end])
        end = int(predecessors[end])

    points = np.asarray(path[::-1])
    z_values = np.unique(points[:, 0])

    if np.any(np.diff(z_values) != 1):
        raise ValueError("centerline must progress along the third image axis")

    return points


def _prepare_spline_points(
    points: np.ndarray,
    mask: np.ndarray,
    spacing: np.ndarray,
    centerline_smoothing_mm: float,
) -> tuple[np.ndarray, float, float]:
    """Prepare smoothed, endpoint-extended spline input points.

    Parameters
    ----------
    points : numpy.ndarray, shape (N, 3)
        Ordered skeleton voxel indices in z, y, x order.
    mask : numpy.ndarray
        Original selected segmentation in z, y, x array order.
    spacing : numpy.ndarray, shape (3,)
        Voxel spacing in x, y, z order, in millimeters.
    centerline_smoothing_mm : float
        Gaussian lateral smoothing in millimeters.

    Returns
    -------
    physical : numpy.ndarray, shape (M, 3)
        Spline input points in x, y, z image-axis millimeters.
    start_z, end_z : float
        First and last occupied segmentation z coordinates in millimeters.
    """

    z_values = np.unique(points[:, 0])
    centers = np.array([points[points[:, 0] == z].mean(axis=0) for z in z_values])

    # Work in image-axis millimeters. Direction is orthonormal, so physical
    # lengths and angles are preserved in this coordinate system.
    physical = centers[:, ::-1] * spacing

    if centerline_smoothing_mm:
        physical[:, :2] = gaussian_filter1d(
            physical[:, :2],
            centerline_smoothing_mm / spacing[2],
            axis=0,
            mode="nearest",
        )

    # Thinning often shortens the skeleton; extend its endpoint directions to
    # the first and last occupied slices of the selected segmentation.
    occupied = np.flatnonzero(np.any(mask, axis=(1, 2)))
    start_z, end_z = occupied[[0, -1]] * spacing[2]

    # Fit endpoint slopes over several slices to avoid extrapolating a single
    # voxel-sized step far beyond the end of the skeleton.
    window = min(
        len(physical),
        max(2, int(np.ceil(2 * centerline_smoothing_mm / spacing[2])) + 1),
    )
    start_slope = (physical[window - 1] - physical[0]) / (
        physical[window - 1, 2] - physical[0, 2]
    )
    end_slope = (physical[-1] - physical[-window]) / (
        physical[-1, 2] - physical[-window, 2]
    )

    if start_z < physical[0, 2]:
        physical = np.vstack(
            (physical[0] + start_slope * (start_z - physical[0, 2]), physical)
        )
    if end_z > physical[-1, 2]:
        physical = np.vstack(
            (physical, physical[-1] + end_slope * (end_z - physical[-1, 2]))
        )

    return physical, start_z, end_z


def _sample_centerline(
    physical: np.ndarray,
    start_z: float,
    end_z: float,
    spacing: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample the centerline at approximately uniform arc-length intervals.

    Parameters
    ----------
    physical : numpy.ndarray, shape (N, 3)
        Spline input points in x, y, z image-axis millimeters.
    start_z, end_z : float
        Spline endpoint z coordinates in millimeters.
    spacing : numpy.ndarray, shape (3,)
        Image spacing in x, y, z order, in millimeters. Its z component sets
        the arc-length sampling interval.

    Returns
    -------
    centers, tangents, curve : tuple of numpy.ndarray
        Sampled centers and unit tangents, followed by the densely sampled
        spline used to approximate its arc length.
    """
    # Sample the centerline at uniform arc-length intervals.
    count = max(1000, 20 * int(np.ceil((end_z - start_z) / spacing[2])) + 1)
    spline, parameters, curve, arc = _spline_table(physical, count)
    length = arc[-1]
    slice_count = max(2, int(np.floor(length / spacing[2] + 0.5)) + 1)
    distances = np.arange(slice_count) * spacing[2]
    centers_out, tangents = _evaluate_centerline(spline, parameters, arc, distances)

    return centers_out, tangents, curve


def _spline_table(
    points: np.ndarray, count: int
) -> tuple[PchipInterpolator, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a PCHIP spline and tabulate its approximate arc length.

    Parameters
    ----------
    points : numpy.ndarray, shape (N, 3)
        Spline input points in x, y, z image-axis millimeters, ordered by z.
    count : int
        Number of uniformly spaced z parameters used in the lookup table.

    Returns
    -------
    spline : scipy.interpolate.PchipInterpolator
        Fitted vector-valued spline parameterized by image-axis z.
    parameters : numpy.ndarray, shape (count,)
        Sampled z parameters in millimeters.
    curve : numpy.ndarray, shape (count, 3)
        Sampled x, y, z positions in image-axis millimeters.
    arc : numpy.ndarray, shape (count,)
        Approximate cumulative arc lengths in millimeters from the first point.
    """
    spline = PchipInterpolator(points[:, 2], points, axis=0)
    parameters = np.linspace(points[0, 2], points[-1, 2], count)
    curve = spline(parameters)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    return spline, parameters, curve, arc


def _evaluate_centerline(
    spline: PchipInterpolator,
    parameters: np.ndarray,
    arc: np.ndarray,
    distances: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate spline positions and unit tangents at given arc lengths.

    Parameters
    ----------
    spline : scipy.interpolate.PchipInterpolator
        Vector-valued spline parameterized by image-axis z.
    parameters : numpy.ndarray
        Sampled z parameters corresponding to ``arc``.
    arc : numpy.ndarray
        Increasing approximate arc lengths in millimeters.
    distances : numpy.ndarray
        Requested arc lengths in millimeters, measured from the first point.

    Returns
    -------
    centers, tangents : tuple of numpy.ndarray
        Positions in image-axis millimeters and unit tangents, each with shape
        (N, 3). Distances outside the spline are extended along endpoint tangents.
    """
    u = np.interp(distances, arc, parameters)
    centers = spline(u)
    tangents = spline.derivative()(u)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    centers += (distances - np.clip(distances, 0, arc[-1]))[:, None] * tangents
    return centers, tangents


@with_cli_config(log_platform_and_packages=False)
def main(
    segmentation_input: Path,
    segmentation_output: Path,
    canal_label: int | str,
    image_input: Path | None = None,
    image_output: Path | None = None,
    centerline_smoothing_mm: float | str = 5.0,
):
    label_map = load_label_map(segmentation_input)

    if image_input:
        image = load_image(image_input)

    result = straighten(
        label_map=label_map,
        label=int(canal_label),
        centerline_smoothing_mm=float(centerline_smoothing_mm),
        additional_images=[
            image,
        ]
        if image_input
        else None,
        additional_interpolation_orders=[
            1,
        ]
        if image_input
        else None,
        smoothing_mm=2,
    )

    if image_input:
        straightened = result[0]
        straighted_image = result[1][0]
    else:
        straightened = result
        straighted_image = None

    sitk.WriteImage(straightened, segmentation_output)

    if image_output and straighted_image:
        sitk.WriteImage(straighted_image, image_output)


if __name__ == "__main__":
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level=logging.INFO)
    stream_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(stream_handler)

    main()
